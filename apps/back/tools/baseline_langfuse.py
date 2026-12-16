"""Record a `baseline run` in Langfuse as an experiment, next to the local JSON result file.

- One Langfuse dataset per sample (`baseline/<sample>`): an item per sample article, with a deterministic id
  (sample name + link), so syncing again only adds missing items. Article text is not uploaded (the sample stays
  local); items carry title, link, source, publication time, and whether the fetch produced text.
- Each pipeline run of a `baseline run` is a dataset run `<sample>/<timestamp>/<sha>/run-<i>`; one more run
  `<sample>/<timestamp>/<sha>/mean` carries the means over the runs. A run's item outputs say what the pipeline did
  with each article (linked to events, discarded). Run scores are the metrics the local JSON and the summary table
  report (latency, per-event latency, events, tokens, attempts, judger means, failures); deterministic score ids,
  so recording again updates them.
- Run metadata: models and prompt versions, a fixed list of settings (never keys), sample, git SHA, result file.

The pipeline's own `overall_score` scores are not touched. Used only by tools/baseline.py, never by the API.
"""

import uuid
from collections.abc import Callable
from typing import Any

from langfuse.api import NotFoundError

DATASET_PREFIX = "baseline"

# Settings copied into run metadata. A fixed list on purpose: nothing secret can end up in Langfuse.
METADATA_SETTINGS = (
    "EMBEDDING_MODEL", "AGENT_TEMPERATURE", "JUDGER_TEMPERATURE", "AGENT_MAX_RETRIES", "JUDGER_MAX_RETRIES",
    "EVENT_CONCURRENCY", "FETCH_CONCURRENCY", "FETCH_PER_HOST", "FETCH_TOTAL_TIMEOUT_SECONDS",
    "LLM_TIMEOUT_SECONDS", "OLLAMA_NUM_CTX", "EMBED_BATCH_TOKENS", "UNCERTAIN_RESOLUTION_ENABLED",
)


class LangfuseUnavailable(SystemExit):
    """Langfuse is not configured or not reachable. A SystemExit so the CLI prints the message and stops."""


def _is_empty(key) -> bool:
    """None, '' or a SecretStr holding ''."""
    value = key.get_secret_value() if hasattr(key, "get_secret_value") else key
    return not value


def preflight(settings, make_client: Callable[[], Any]):
    """Return a working Langfuse client, or raise LangfuseUnavailable. Call before the costly replay starts."""
    hint = "Fix it, or pass --no-langfuse to run without recording the experiment."
    if _is_empty(settings.LANGFUSE_PUBLIC_KEY) or _is_empty(settings.LANGFUSE_SECRET_KEY):
        raise LangfuseUnavailable(
            f"Langfuse keys are missing (LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY in apps/back/.env). {hint}")
    if not settings.LANGFUSE_TRACING_ENABLED:
        raise LangfuseUnavailable(f"LANGFUSE_TRACING_ENABLED is false, so experiment traces would be dropped. {hint}")
    try:
        lf = make_client()
        ok = lf.auth_check()
    except Exception as exc:  # noqa: BLE001 - any failure to reach or authenticate is the same answer
        raise LangfuseUnavailable(
            f"Langfuse is not reachable at {settings.LANGFUSE_BASE_URL}: {type(exc).__name__}: {exc}. {hint}"
        ) from exc
    if not ok:
        raise LangfuseUnavailable(f"Langfuse at {settings.LANGFUSE_BASE_URL} rejected the keys. {hint}")
    return lf


def dataset_name(sample_name: str) -> str:
    return f"{DATASET_PREFIX}/{sample_name}"


def item_id(dataset: str, link: str) -> str:
    """Deterministic dataset item id (an article's link is unique within a sample)."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"tellme/{dataset}/{link}"))


def item_payload(result: dict) -> dict:
    return {
        "input": {k: result.get(k) for k in ("title", "link", "source", "published_at", "article_language")},
        "metadata": {"has_content": bool(result.get("content")), "fetch_error": result.get("fetch_error")},
    }


def sync_dataset(lf, sample_name: str, sample: dict, log=print) -> dict[str, Any]:
    """Create the dataset and its missing items; return {article link: DatasetItem}."""
    name = dataset_name(sample_name)
    try:
        existing = {item.id for item in lf.get_dataset(name).items}
    except NotFoundError:
        lf.create_dataset(
            name=name, description=f"Articles of baseline sample {sample_name} (tools/baseline.py).",
            metadata={"sample": sample_name, "query_list": sample["query_list"],
                      "time_range": sample["time_range"], "language": sample["language"]})
        existing = set()
    missing = [r for r in sample["results"] if item_id(name, r["link"]) not in existing]
    for r in missing:
        lf.create_dataset_item(dataset_name=name, id=item_id(name, r["link"]), **item_payload(r))
    if missing:
        log(f"Langfuse dataset {name}: added {len(missing)} items")
    items = {item.id: item for item in lf.get_dataset(name).items}
    out = {}
    for r in sample["results"]:
        item = items.get(item_id(name, r["link"]))
        if item is None:
            raise RuntimeError(f"dataset item for {r['link']} missing after sync")
        out[r["link"]] = item
    return out


def article_outcomes(conn, links: list[str]) -> dict[str, dict]:
    """What the pipeline did with each article, read from the baseline database after a run."""
    rows = conn.execute(
        "SELECT a.link, a.discarded, a.content_status, "
        "(SELECT count(*) FROM event_article_relationships r WHERE r.article_id = a.id) "
        "FROM articles a WHERE a.link = ANY(%s)", (links,)).fetchall()
    found = {link: {"in_events": int(n), "discarded": bool(discarded), "content_status": status}
             for link, discarded, status, n in rows}
    return {link: found.get(link, {"in_events": 0, "discarded": False, "content_status": None}) for link in links}


def flatten_scores(agg: dict) -> dict[str, float]:
    """The numbers the summary table shows, one named score each, from an `aggregate()` result.
    For a single run the means are that run's values."""
    scores: dict[str, float] = {}

    def put(name: str, dist: dict | None) -> None:
        if dist:
            scores[name] = float(dist["mean"])

    put("latency_wall_seconds", agg.get("wall_seconds"))
    for stage, dist in (agg.get("stage_seconds") or {}).items():
        put(f"stage_seconds.{stage}", dist)
    put("events", agg.get("events_per_run"))
    put("seconds_per_event", agg.get("seconds_per_event"))
    put("event_stage_seconds", agg.get("event_stage_seconds"))
    put("event_stage_seconds_per_event", agg.get("event_stage_seconds_per_event"))
    for step, s in (agg.get("steps") or {}).items():
        put(f"{step}.attempts_per_call", s.get("attempts_per_call"))
        put(f"{step}.input_tokens", s.get("input_tokens_per_run"))
        put(f"{step}.output_tokens", s.get("output_tokens_per_run"))
        scores[f"{step}.failed_calls"] = float(s.get("failed_calls", 0))
    for judger, dist in (agg.get("judger_overall_score") or {}).items():
        put(f"judger.{judger}", dist)
    scores["failed_runs"] = float(agg.get("failed_runs", 0))
    scores["failure_rate"] = float(agg.get("failure_rate") or 0.0)
    scores["judger_failures"] = float(agg.get("judger_failures", 0))
    return scores


def run_metadata(result: dict, settings, result_file: str, run_name: str) -> dict[str, str]:
    """Flat string metadata (Langfuse experiment metadata is str -> str). No secrets: settings come from a fixed list."""
    config = result["config"]
    commit = str(config.get("git_commit") or "")
    meta = {
        "run_name": run_name,
        "sample": result["sample"]["name"],
        "sample_sha256": result["sample"]["sha256"],
        "articles": str(result["sample"]["articles"]),
        "git_commit": commit,
        "git_short_sha": short_sha(config),
        "git_dirty": str(bool(config.get("git_dirty"))),
        "result_file": result_file,
    }
    for step, roles in config["steps"].items():
        for role, v in roles.items():
            meta[f"{step}.{role}"] = f"{v['source']}/{v['model']}@{v['prompt_version']}"
    for key in METADATA_SETTINGS:
        if hasattr(settings, key):
            meta[key] = str(getattr(settings, key))
    return meta


def short_sha(config: dict) -> str:
    commit = str(config.get("git_commit") or "")
    short = commit[:7] or "nogit"
    return f"{short}-dirty" if config.get("git_dirty") else short


def base_run_name(sample_name: str, stamp: str, config: dict) -> str:
    return f"{sample_name}/{stamp}/{short_sha(config)}"


def record_run(lf, *, sample_name: str, items: dict[str, Any], run_name: str, description: str, metadata: dict,
               outputs: dict[str, dict], scores: dict[str, float], log=print) -> dict:
    """One dataset run: every sample article gets a trace holding its outcome; the metrics are run-level scores."""
    dataset = dataset_name(sample_name)
    exp_id = lf.create_trace_id(seed=f"{dataset}/{run_name}")
    by_item = {items[link].id: outputs.get(link, {}) for link in items}

    def _task(*, item, **_):
        return by_item[item.id]

    def _evaluate(*, output, **_):
        if not isinstance(output, dict) or "in_events" not in output:
            return []
        return [{"name": "article_in_event", "value": 1.0 if output["in_events"] else 0.0}]

    result = lf.run_experiment(
        name=dataset, run_name=run_name, description=description, data=list(items.values()), task=_task,
        evaluators=[_evaluate], max_concurrency=1, metadata=metadata, experiment_id=exp_id)
    for name, value in scores.items():
        lf.create_score(dataset_run_id=exp_id, name=name, value=float(value), data_type="NUMERIC",
                        score_id=f"{exp_id}-{name}", comment=run_name)
    url = getattr(result, "experiment_url", None)
    log(f"Langfuse run {run_name}: {len(scores)} scores" + (f" ({url})" if url else ""))
    return {"run_name": run_name, "experiment_id": exp_id, "url": url, "scores": len(scores)}


def record_baseline(lf, *, sample_name: str, sample: dict, result: dict, runs: list, outcomes: list[dict[str, dict]],
                    settings, result_file: str, stamp: str, log=print) -> list[dict]:
    """Sync the dataset and record one run per pipeline run plus a `mean` run. Returns what was recorded."""
    from tools.baseline import aggregate

    items = sync_dataset(lf, sample_name, sample, log=log)
    base = base_run_name(sample_name, stamp, result["config"])
    recorded = []
    for i, (run, out) in enumerate(zip(runs, outcomes, strict=True), start=1):
        name = f"{base}/run-{i}"
        recorded.append(record_run(
            lf, sample_name=sample_name, items=items, run_name=name,
            description=f"baseline run {i}/{len(runs)} of sample {sample_name}",
            metadata=run_metadata(result, settings, result_file, name) | {"run_index": str(i), "ok": str(run.ok)},
            outputs=out, scores=flatten_scores(aggregate([run])), log=log))
    name = f"{base}/mean"
    merged = {link: {"runs": [o.get(link) for o in outcomes]} for link in items}
    recorded.append(record_run(
        lf, sample_name=sample_name, items=items, run_name=name,
        description=f"means over {len(runs)} baseline run(s) of sample {sample_name}",
        metadata=run_metadata(result, settings, result_file, name) | {"runs": str(len(runs))},
        outputs=merged, scores=flatten_scores(result["aggregate"]), log=log))
    lf.flush()
    return recorded
