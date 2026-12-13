"""Every Jev-experiment run is traced in Langfuse.

- One Langfuse dataset per exported dataset (`jev-judger/<dataset>`): an item per judged agent call (agent input and
  output, judger name and prompt version; gemma's score as the expected output), linked to the original trace and
  generation. Items have deterministic ids, so syncing again only adds missing rows.
- Each run (Jev, a reference judge, a gemma rerun) is a Langfuse experiment on that dataset with a deterministic
  experiment id (dataset + run name), so an interrupted run resumes into the same experiment. Each row is one
  experiment trace, with the judge's LLM call (or Jev's decision) inside it and item scores on it.
- `report` posts the run's aggregate metrics as experiment-level scores with deterministic ids (re-reporting updates
  them).

The original `overall_score` scores on the pipeline traces are never written: experiment scores go to the
experiment's own traces, under other names.
"""

import json
from collections.abc import Callable
from typing import Any
from pathlib import Path

from langfuse.api import NotFoundError

DATASET_PREFIX = "jev-judger"
ORIGINAL_SCORE_NAME = "overall_score"


def langfuse_dataset_name(dataset: str) -> str:
    return f"{DATASET_PREFIX}/{dataset}"


def item_id(langfuse_dataset: str, score_id: str) -> str:
    """Deterministic, globally unique dataset item id (Langfuse ids are never sent to an LLM)."""
    import uuid

    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"tellme/{langfuse_dataset}/{score_id}"))


def item_payload(row: dict) -> dict:
    return {
        "input": {k: row[k] for k in ("step", "judger_name", "judger_prompt_version", "agent_input",
                                      "agent_output")},
        "expected_output": {"gemma_score": row["gemma_score"]},
        "metadata": {k: row.get(k) for k in ("score_id", "trace_id", "observation_id", "generation_id",
                                             "agent_model", "agent_prompt_version", "scored_at")},
        "source_trace_id": row["trace_id"],
        "source_observation_id": row.get("generation_id") or row.get("observation_id"),
    }


def sync_dataset(lf, dataset: str, rows: list[dict], log=print) -> dict[str, Any]:
    """Create the Langfuse dataset and its missing items; return {score_id: DatasetItem} for `rows`."""
    name = langfuse_dataset_name(dataset)
    try:
        existing = {item.id for item in lf.get_dataset(name).items}
    except NotFoundError:
        lf.create_dataset(name=name, description=f"Judged agent calls exported from Langfuse ({dataset}); "
                          "expected output = gemma overall_score. Jev experiment, tools/jev_experiment.",
                          metadata={"source": "uv run jev-exp export", "dataset": dataset})
        existing = set()
    missing = [r for r in rows if item_id(name, r["score_id"]) not in existing]
    for row in missing:
        lf.create_dataset_item(dataset_name=name, id=item_id(name, row["score_id"]), **item_payload(row))
    if missing:
        log(f"Langfuse dataset {name}: added {len(missing)} items")
    items = {item.id: item for item in lf.get_dataset(name).items}
    out = {}
    for row in rows:
        item = items.get(item_id(name, row["score_id"]))
        if item is None:
            raise RuntimeError(f"dataset item for {row['score_id']} missing after sync")
        out[row["score_id"]] = item
    return out


def experiment_id(lf, dataset: str, run_name: str) -> str:
    return lf.create_trace_id(seed=f"{langfuse_dataset_name(dataset)}/{run_name}")


def read_records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def latest_records(records: list[dict]) -> list[dict]:
    """The last record per score_id (a failed row is retried by appending a new record), in first-seen order."""
    latest: dict[str, dict] = {}
    for r in records:
        latest[r["score_id"]] = r
    return list(latest.values())


def sidecar_path(out: Path) -> Path:
    return out.with_name(out.name.removesuffix(".jsonl") + ".langfuse.json")


def run_traced(lf, *, dataset: str, rows: list[dict], items: dict[str, Any], experiment_name: str,
               run_name: str, description: str, metadata: dict, task: Callable[[dict], dict],
               evaluator: Callable[[dict], list[dict]], out: Path, log=print) -> dict:
    """Run `task(row) -> record` on the rows not yet in `out` as one Langfuse experiment; append each record to
    `out` (with its experiment trace id; rows whose last record is an error run again) and score the trace with `evaluator(record)`."""
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {r["score_id"] for r in latest_records(read_records(out)) if "error" not in r}  # failed rows retry
    todo = [r for r in rows if r["score_id"] not in done]
    exp_id = experiment_id(lf, dataset, run_name)
    sidecar = {"langfuse_dataset": langfuse_dataset_name(dataset), "experiment_name": experiment_name,
               "run_name": run_name, "experiment_id": exp_id, "metadata": metadata}
    previous = sidecar_path(out)
    if previous.exists():
        sidecar = json.loads(previous.read_text(encoding="utf-8")) | sidecar  # keeps the experiment url
    if not todo:
        log(f"{run_name}: nothing new ({len(done)} rows already in {out.name})")
        previous.write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
        return sidecar | {"n": 0}

    row_by_item = {items[r["score_id"]].id: r for r in todo}
    count = {"n": 0}

    def _task(*, item, **_):
        row = row_by_item[item.id]
        record = task(row) | {"langfuse_trace_id": lf.get_current_trace_id(), "experiment_id": exp_id}
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        count["n"] += 1
        log(f"[{count['n']}/{len(todo)}] {row['step']}: gemma {row['gemma_score']:.2f} -> {_short(record)}")
        return record

    def _evaluate(*, output, **_):
        return evaluator(output) if isinstance(output, dict) else []

    result = lf.run_experiment(
        name=experiment_name, run_name=run_name, description=description,
        data=[items[r["score_id"]] for r in todo], task=_task, evaluators=[_evaluate], max_concurrency=1,
        metadata={k: str(v) for k, v in metadata.items()}, experiment_id=exp_id)
    sidecar["experiment_url"] = result.experiment_url
    sidecar_path(out).write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    return sidecar | {"n": count["n"]}


def _short(record: dict) -> str:
    if "error" in record:
        return f"error {record['error']}"
    if "judge_score" in record:
        return f"{record['judge_score']:.2f}"
    if "expected_score" in record:
        return f"jev {record['expected_score']:.2f}"
    return "?"


def judge_evaluator(record: dict) -> list[dict]:
    if record.get("judge_score") is None:
        return []
    return [{"name": "judge_score", "value": record["judge_score"]},
            {"name": "abs_error_vs_gemma", "value": round(abs(record["judge_score"] - record["gemma_score"]), 4)}]


def jev_evaluator(record: dict) -> list[dict]:
    if record.get("expected_score") is None:
        return []
    return [{"name": "jev_expected_score", "value": record["expected_score"]},
            {"name": "abs_error_vs_gemma", "value": round(abs(record["expected_score"] - record["gemma_score"]), 4)}]


def post_run_scores(lf, exp_id: str, metrics: dict[str, float | None], comment: str) -> int:
    """Aggregate metrics as experiment-level scores; deterministic ids so a new report updates them."""
    n = 0
    for name, value in metrics.items():
        if value is None or name == ORIGINAL_SCORE_NAME:
            continue
        lf.create_score(dataset_run_id=exp_id, name=name, value=float(value), data_type="NUMERIC",
                        score_id=f"{exp_id}-{name}", comment=comment)
        n += 1
    return n
