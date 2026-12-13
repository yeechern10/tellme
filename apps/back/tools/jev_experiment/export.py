"""Export judged agent calls from Langfuse: (agent input, DeepSeek output, gemma `overall_score`) per call.

How a score is matched to the agent call it judged (see app/llm/agent_runner.py and app/llm/invoke.py):

- score.subject.id is the step span (`event_summary`, `match_keywords_to_event`, ...) that called `run_agent`.
- Each `run_agent` call makes one `invoke_with_retries` span under it, whose metadata records `final_status` and
  `total_attempts`. Each attempt makes one LangChain GENERATION, but the LangChain callback is bound to the step span
  (`get_langfuse_callback_for_current_span()` in `run_agent`), so the generations sit beside the call span, not in
  it. A call's generations are those under the step span that start inside the call span's [start, end] window;
  calls within one step span run one after another, so the windows don't overlap.
- A step span with several calls (grouping batches `B<k>`, summary batches `<event_ref>-<k>`) is resolved with the
  batch number in the score's `score_ref`; without one the row is ambiguous and skipped.
- The successful generation is the `total_attempts`-th one, and its output must validate against the step's schema.

Anything that cannot be matched uniquely is skipped and counted by reason, never guessed.
"""

import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, ValidationError

from app.llm.outputs import (
    EventGroupingAgentResult,
    EventKeywordMatchingAgentResult,
    EventResolutionAgentResult,
    EventSummaryAgentResult,
    UncertainResolutionAgentResult,
)

from .anchors import is_included

JUDGER_STEPS: dict[str, tuple[str, type[BaseModel]]] = {
    "article_event_grouping_judger": ("article_event_grouping", EventGroupingAgentResult),
    "event_resolution_judger": ("event_resolution", EventResolutionAgentResult),
    "event_summary_judger": ("event_summary", EventSummaryAgentResult),
    "event_keyword_matching_judger": ("event_keyword_matching", EventKeywordMatchingAgentResult),
    "uncertain_resolution_judger": ("uncertain_resolution", UncertainResolutionAgentResult),
}
CALL_SPAN = "invoke_with_retries"
_SCORE_SUFFIX = ".overall_score"
_BATCH_RE = re.compile(r"^B(\d+)$|-(\d+)$")


@dataclass
class ExportStats:
    exported: Counter = field(default_factory=Counter)   # (step, agent prompt version) -> rows
    skipped: Counter = field(default_factory=Counter)    # reason -> rows

    def as_dict(self) -> dict:
        return {"exported": {f"{s} {v}": n for (s, v), n in sorted(self.exported.items())},
                "skipped": dict(sorted(self.skipped.items()))}


class Skip(Exception):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def parse_score_id(score_id: str, trace_id: str) -> tuple[str, str]:
    """`<trace_id>-<judger_name>[-<score_ref>].overall_score` -> (judger_name, score_ref). Refs may contain dashes
    (`new_event_1-2`), so the judger name is matched against the known names rather than split on dashes."""
    prefix = f"{trace_id}-"
    if not (score_id.startswith(prefix) and score_id.endswith(_SCORE_SUFFIX)):
        raise Skip("score_id_unparsed")
    body = score_id[len(prefix):-len(_SCORE_SUFFIX)]
    for name in sorted(JUDGER_STEPS, key=len, reverse=True):
        if body == name:
            return name, ""
        if body.startswith(name + "-"):
            return name, body[len(name) + 1:]
    raise Skip("judger_not_in_pipeline")


def batch_index(score_ref: str) -> int | None:
    m = _BATCH_RE.search(score_ref or "")
    if not m:
        return None
    return int(m.group(1) or m.group(2))


def _start(o: dict) -> str:
    return str(o.get("startTime") or "")


class TraceTree:
    def __init__(self, observations: Iterable[dict]):
        self.by_id: dict[str, dict] = {}
        self.children: dict[str | None, list[dict]] = defaultdict(list)
        for o in observations:
            self.by_id[o["id"]] = o
            self.children[o.get("parentObservationId")].append(o)
        for kids in self.children.values():
            kids.sort(key=_start)

    def descendants(self, oid: str, *, stop_at: str | None = None) -> Iterator[dict]:
        """Depth-first, in start order; does not descend into observations named `stop_at`."""
        for child in self.children.get(oid, []):
            yield child
            if stop_at is None or child.get("name") != stop_at:
                yield from self.descendants(child["id"], stop_at=stop_at)


def find_generation(tree: TraceTree, subject_id: str, score_ref: str) -> dict:
    subject = tree.by_id.get(subject_id)
    if subject is None:
        raise Skip("observation_missing")
    if subject.get("name") == CALL_SPAN:
        calls = [subject]
        scope = subject.get("parentObservationId")
        if not scope:
            raise Skip("no_step_span")
    else:
        calls = sorted((o for o in tree.descendants(subject_id, stop_at=CALL_SPAN) if o.get("name") == CALL_SPAN),
                       key=_start)
        scope = subject_id
    if not calls:
        raise Skip("no_agent_call")
    if len(calls) == 1:
        call = calls[0]
    else:
        k = batch_index(score_ref)
        if k is None or not 1 <= k <= len(calls):
            raise Skip("ambiguous_call")
        call = calls[k - 1]

    meta = call.get("metadata") or {}
    if meta.get("final_status") != "success":
        raise Skip("call_not_successful")
    try:
        attempts = int(meta.get("total_attempts"))
    except (TypeError, ValueError):
        raise Skip("attempts_unknown") from None
    begin, end = _start(call), str(call.get("endTime") or "")
    if not begin or not end:
        raise Skip("call_unfinished")
    generations = sorted((o for o in tree.descendants(scope, stop_at=CALL_SPAN)
                          if o.get("type") == "GENERATION" and begin <= _start(o) <= end), key=_start)
    if len(generations) != attempts:
        raise Skip("attempts_mismatch")  # one generation per attempt is what invoke_with_retries produces
    return generations[attempts - 1]


def _as_json(value):
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value


def extract_io(generation: dict, schema: type[BaseModel]) -> tuple[str, str]:
    """(the HumanMessage text the agent got, the validated output dumped as the judger saw it)."""
    messages = _as_json(generation.get("input"))
    if not isinstance(messages, list):
        raise Skip("input_unparsed")
    human = [m.get("content") for m in messages if isinstance(m, dict) and m.get("role") in ("user", "human")]
    if len(human) != 1 or not isinstance(human[0], str):
        raise Skip("input_unparsed")
    output = _as_json(generation.get("output"))
    content = output.get("content") if isinstance(output, dict) else output
    if not isinstance(content, str) or not content.strip():
        raise Skip("output_missing")
    try:
        validated = schema.model_validate_json(content)
    except ValidationError:
        raise Skip("output_invalid") from None
    return human[0], validated.model_dump_json()


def iter_scores(api, since: datetime | None = None) -> Iterator[dict]:
    cursor = None
    while True:
        page = api.scores.get_many(name="overall_score", limit=100, cursor=cursor, fields="details,subject",
                                   from_timestamp=since).dict()
        yield from page["data"]
        cursor = (page.get("meta") or {}).get("cursor")
        if not cursor or not page["data"]:
            return


def fetch_trace(api, trace_id: str) -> TraceTree:
    """All observations of a trace (structure without I/O), plus I/O for its generations only."""
    def pages(**kw):
        cursor = None
        while True:
            page = api.observations.get_many(trace_id=trace_id, limit=100, cursor=cursor, **kw).dict()
            yield from page["data"]
            cursor = (page.get("meta") or {}).get("cursor")
            if not cursor or not page["data"]:
                return

    observations = {o["id"]: o for o in pages(fields="core,basic,metadata")}
    for g in pages(fields="core,basic,io", type="GENERATION"):
        if g["id"] in observations:
            observations[g["id"]] = {**observations[g["id"]], "input": g.get("input"), "output": g.get("output")}
    return TraceTree(observations.values())


def export_rows(api, since: datetime | None = None, stats: ExportStats | None = None) -> Iterator[dict]:
    stats = stats if stats is not None else ExportStats()
    traces: dict[str, TraceTree] = {}
    for score in iter_scores(api, since):
        subject = score.get("subject") or {}
        trace_id = subject.get("traceId") or ""
        meta = score.get("metadata") or {}
        try:
            if subject.get("kind") != "observation" or not trace_id or not subject.get("id"):
                raise Skip("no_observation_subject")
            judger_name, score_ref = parse_score_id(score["id"], trace_id)
            if meta.get("judger_name") not in (None, judger_name):
                raise Skip("judger_name_conflict")
            judger_version = meta.get("judger_prompt_version")
            if not is_included(judger_name, judger_version or ""):
                raise Skip("judger_version_not_included")
            if meta.get("judger_model_name") not in (None, "gemma4:e4b"):
                raise Skip("judger_model_not_gemma")
            step, schema = JUDGER_STEPS[judger_name]
            if trace_id not in traces:
                traces[trace_id] = fetch_trace(api, trace_id)
            generation = find_generation(traces[trace_id], subject["id"], score_ref)
            agent_input, agent_output = extract_io(generation, schema)
        except Skip as s:
            stats.skipped[s.reason] += 1
            continue
        agent_version = meta.get("prompt_version") or ""
        stats.exported[(step, agent_version)] += 1
        yield {
            "step": step,
            "judger_name": judger_name,
            "judger_prompt_version": judger_version,
            "agent_prompt_version": agent_version,
            "agent_model": meta.get("model_name"),
            "trace_id": trace_id,
            "observation_id": subject["id"],
            "generation_id": generation["id"],
            "score_id": score["id"],
            "score_ref": score_ref,
            "scored_at": str(score.get("timestamp")),
            "gemma_score": float(score["value"]),
            "agent_input": agent_input,
            "agent_output": agent_output,
        }


def write_jsonl(rows: Iterable[dict], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
