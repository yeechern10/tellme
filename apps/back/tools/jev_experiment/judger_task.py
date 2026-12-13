"""Task 1: ask Jev the judger's question on an exported agent call, as a Score over the rubric's six levels."""

import json
import re
import time
from collections.abc import Iterable
from pathlib import Path

from app.llm.evaluation.llm_judger import fit_agent_input
from app.llm.prompts import get_prompt

from .anchors import anchors_for
from .backend import JevBackend, score_question
from .metrics import LEVELS, expected_score

QUESTION_ID = "overall_score"
INSTRUCTIONS = (
    "You are the judge described in `rubric`. Apply the rubric to `agent_output`, the answer the agent gave for "
    "`agent_input`, and rate the output's overall quality on the rubric's anchors."
)
_UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.I)


class StateTooLong(ValueError):
    pass


def build_request(row: dict, backend: JevBackend) -> tuple[dict, dict, bool]:
    """(state, questions, agent_input_was_cut) for one exported row. Raises StateTooLong when even the rubric and the
    agent output alone don't fit, and ValueError if a UUID would reach the model (hard constraint)."""
    judger, version = row["judger_name"], row["judger_prompt_version"]
    rubric = get_prompt(judger, version=version)
    anchors = anchors_for(judger, version)
    # fit_agent_input estimates 3 characters per token (an overestimate for English) and reserves room for an answer;
    # the question and its options get their own head budget.
    fitted = fit_agent_input(row["agent_input"], row["agent_output"], rubric,
                             backend.context_tokens - backend.head_tokens)
    if fitted is None:
        raise StateTooLong(f"{judger}: rubric + agent output exceed {backend.context_tokens} tokens")
    state = {"rubric": rubric, "agent_input": fitted, "agent_output": row["agent_output"]}
    if _UUID_RE.search(json.dumps(state)):
        raise ValueError(f"UUID in the Jev state for {row['score_id']}: LLMs only ever see short refs")
    levels = [(f"{level:.1f}", anchors[level]) for level in LEVELS]
    return state, {QUESTION_ID: score_question(INSTRUCTIONS, levels)}, fitted is not row["agent_input"]


def probabilities(answer: dict) -> list[float]:
    """Level probabilities from a score answer, lowest level first (jev-style keys levels by index '0'..'5')."""
    probs = answer["probabilities"]
    out = [float(probs[str(i)]) for i in range(len(LEVELS))]
    total = sum(out)
    if not 0.99 <= total <= 1.01:
        raise ValueError(f"probabilities sum to {total}")
    return [p / total for p in out]


def predict(row: dict, backend: JevBackend) -> dict:
    """One prediction record: ids, labels and Jev's probabilities. No agent input or output text."""
    record = {k: row[k] for k in ("score_id", "step", "judger_name", "judger_prompt_version",
                                  "agent_prompt_version", "gemma_score")}
    try:
        state, questions, cut = build_request(row, backend)
    except StateTooLong as e:
        return {**record, "error": "state_too_long", "detail": str(e)}
    started = time.perf_counter()
    try:
        response = backend.decide(state, questions)
        probs = probabilities(response["answers"][QUESTION_ID])
    except Exception as e:  # a model error on one row is a result to count, not a crash of the run
        return {**record, "error": type(e).__name__, "detail": str(e)[:500]}
    return {**record, "probs": probs, "expected_score": expected_score(probs), "agent_input_cut": cut,
            "input_tokens": (response.get("usage") or {}).get("input_tokens"),
            "latency_s": round(time.perf_counter() - started, 3)}


def done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open(encoding="utf-8") as f:
        return {json.loads(line)["score_id"] for line in f if line.strip()}


def run(rows: Iterable[dict], backend: JevBackend, out: Path, log=print) -> int:
    """Append one prediction per row to `out` (JSONL), skipping rows already there, so a long CPU run resumes."""
    out.parent.mkdir(parents=True, exist_ok=True)
    done = done_ids(out)
    n = 0
    with out.open("a", encoding="utf-8") as f:
        for row in rows:
            if row["score_id"] in done:
                continue
            record = predict(row, backend)
            f.write(json.dumps(record) + "\n")
            f.flush()
            n += 1
            status = record.get("error") or f"E={record['expected_score']:.2f} gemma={record['gemma_score']:.2f}"
            log(f"[{n}] {record['step']}: {status} ({record.get('latency_s', '-')} s)")
    return n


def predict_traced(row: dict, backend: JevBackend, cache: dict[str, dict], cache_path: Path, lf, release: str) -> dict:
    """A prediction for a Langfuse experiment trace: reused from `cache` (an earlier untraced run, marked `cached`)
    or computed now inside a `jev-style.decide` generation and appended to the cache file."""
    if row["score_id"] in cache:
        return cache[row["score_id"]] | {"cached": True}
    with lf.start_as_current_observation(name="jev-style.decide", as_type="generation",
                                         model=f"jev-style-{release}") as gen:
        record = predict(row, backend)
        gen.update(output={k: record.get(k) for k in ("probs", "expected_score", "error")},
                   usage_details={"input": record.get("input_tokens") or 0},
                   metadata={"latency_s": record.get("latency_s"), "agent_input_cut": record.get("agent_input_cut")})
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    cache[row["score_id"]] = record
    return record | {"cached": False}
