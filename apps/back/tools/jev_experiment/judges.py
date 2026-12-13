"""Re-judge exported agent calls with any LLM judge: a reference judge (e.g. openai/gpt-6-sol) or gemma again (its
noise floor). Same rubric (the row's judger prompt version), same input fitting and score parsing as the background
judgers (`llm_judger.judge_agent_output`); only where the score goes differs: it is returned here and logged as a
Langfuse experiment score by `tracing.py`, never as the original `overall_score`."""

import random
import re
import time
from collections import defaultdict
from dataclasses import dataclass

from langchain_openai import ChatOpenAI

from app.llm.evaluation import llm_judger
from app.llm.tokenizer import get_model_context_window_size
from app.packages import get_llm_client

_UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.I)


@dataclass(frozen=True)
class JudgeSpec:
    source: str
    model: str
    temperature: float | None = 0.0
    effort: str | None = None  # openai reasoning effort; temperature is only accepted with "none"
    max_retries: int = 3
    timeout: float = 120.0
    num_ctx: int = 16384  # ollama only

    @property
    def slug(self) -> str:
        """File- and run-name friendly id, e.g. `openai-gpt-6-sol-none-t0`."""
        parts = [self.source, self.model.replace(":", "-").replace("/", "-")]
        if self.effort:
            parts.append(self.effort)
        if self.temperature is not None:
            parts.append(f"t{self.temperature:g}")
        return "-".join(parts)

    def context_tokens(self, logger=None) -> int:
        return get_model_context_window_size(self.model, self.source, logger, num_ctx=self.num_ctx)


def make_client(spec: JudgeSpec, api_key: str):
    """A raw-text judge client. OpenAI reasoning models take `reasoning.effort`, and a temperature only at effort
    "none"; everything else goes through the app's cached clients, as the background judgers do."""
    if spec.source == "openai" and spec.effort:
        temperature = spec.temperature if spec.effort == "none" else None
        client = ChatOpenAI(model=spec.model, api_key=api_key, reasoning={"effort": spec.effort},
                            temperature=temperature, timeout=spec.timeout, max_retries=0)
    else:
        client = get_llm_client(model_source=spec.source, model_name=spec.model, api_key=api_key,
                                temperature=spec.temperature if spec.temperature is not None else 0.0,
                                reasoning=False, timeout=spec.timeout, num_ctx=spec.num_ctx)
    return llm_judger.raw_text_client(client)


def judge_row(row: dict, spec: JudgeSpec, client, context_tokens: int, callback_handler=None, traced=False,
              logger=None) -> dict:
    """One record for the row: ids, gemma's score, the judge's score (or the error). No agent text."""
    record = {k: row[k] for k in ("score_id", "step", "judger_name", "judger_prompt_version",
                                  "agent_prompt_version", "gemma_score")}
    record |= {"judge": spec.slug, "judge_model": spec.model, "judge_source": spec.source,
               "judge_temperature": spec.temperature, "judge_effort": spec.effort}
    if _UUID_RE.search(row["agent_input"]) or _UUID_RE.search(row["agent_output"]):
        raise ValueError(f"UUID in the judge input for {row['score_id']}: LLMs only ever see short refs")
    start = time.perf_counter()
    try:
        judged = llm_judger.judge_agent_output(
            client, row["judger_name"], row["judger_prompt_version"], row["agent_input"], row["agent_output"],
            context_tokens, spec.max_retries, callback_handler=callback_handler, traced=traced,
            trace_id=row["trace_id"], logger=logger)
    except Exception as e:  # recorded per row; the run goes on
        return record | {"error": type(e).__name__, "error_message": str(e)[:300],
                         "latency_s": round(time.perf_counter() - start, 3)}
    if judged is None:
        return record | {"error": "does_not_fit", "latency_s": round(time.perf_counter() - start, 3)}
    score, attempts, cut = judged
    return record | {"judge_score": round(score, 2), "attempts": attempts, "agent_input_cut": cut,
                     "latency_s": round(time.perf_counter() - start, 3)}


def sample_rows(rows: list[dict], n: int, seed: int) -> list[dict]:
    """About n rows, split evenly across steps (all of a step when it has fewer), in a seed-fixed order."""
    by_step: dict[str, list[dict]] = defaultdict(list)
    for row in sorted(rows, key=lambda r: r["score_id"]):
        by_step[row["step"]].append(row)
    rng = random.Random(seed)
    steps = sorted(by_step)
    picked: list[dict] = []
    remaining = n
    for i, step in enumerate(sorted(steps, key=lambda s: len(by_step[s]))):  # small steps first, give the rest on
        share = remaining // (len(steps) - i)
        take = rng.sample(by_step[step], min(share, len(by_step[step])))
        picked += take
        remaining -= len(take)
    return sorted(picked, key=lambda r: r["score_id"])
