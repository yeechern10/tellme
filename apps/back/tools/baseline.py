"""Reproducible baseline measurements for the event pipeline.

  uv run baseline record --name daily-2026-12-11 --query "nvidia" --query "artificial intelligence"
      Real search + real article fetch, once. Saves baselines/samples/<name>/sample.json (git-ignored:
      it holds third-party article text). No LLM calls.

  uv run baseline run --sample daily-2026-12-11 --runs 3
      Replays the sample through the real pipeline with live LLMs, the real embedding model and Langfuse.
      Each run gets a freshly rebuilt `tellme_baseline` database (init.sql + migrations + keywords copied
      from the main DB), so every run starts from the same state. Judgers run after each pipeline run.
      Writes baselines/results/<timestamp>-<sample>.json and prints a summary table, and records the run in
      Langfuse as an experiment (dataset `baseline/<sample>`, one dataset run per run plus a `mean` run, with the
      summary metrics as scores). Langfuse must be configured and reachable, checked before the replay starts;
      --no-langfuse skips the experiment (the traces and judger scores still go to Langfuse).

  uv run baseline compare baselines/results/<before>.json baselines/results/<after>.json
      Side-by-side means and ranges for latency, tokens, attempts and judger scores, plus config changes.
      A change is starred when the after mean falls outside the before run range.

Search results and article text are fixed by the sample; LLM output still varies between runs, so read
the judger scores and token counts as distributions over --runs.
"""

import argparse
import hashlib
import json
import statistics
import subprocess
import threading
import time
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from unittest import mock

from app.core.paths import ROOT_DIR
from tools import baseline_langfuse

BASELINES_DIR = ROOT_DIR / "baselines"
SAMPLES_DIR = BASELINES_DIR / "samples"
RESULTS_DIR = BASELINES_DIR / "results"
BASELINE_DB = "tellme_baseline"

# Step name -> output schema name, used to label agent calls.
STEPS = {
    "EventGroupingAgentResult": "article_event_grouping",
    "EventResolutionAgentResult": "event_resolution",
    "EventSummaryAgentResult": "event_summary",
    "EventKeywordMatchingAgentResult": "event_keyword_matching",
    "UncertainResolutionAgentResult": "uncertain_resolution",
}
STAGES = ["collect_article_pipeline", "group_articles_by_event", "event_resolution", "resolve_uncertain_articles",
          "event_summary", "match_keywords_to_event", "process_events"]
# Stages that run one after another before the event stage: their times are wall time.
SEQUENTIAL_STAGES = ("collect_article_pipeline", "group_articles_by_event", "event_resolution",
                     "resolve_uncertain_articles")


# ---------------------------------------------------------------- sample record / replay

def sample_path(name: str) -> Path:
    return SAMPLES_DIR / name / "sample.json"


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record_sample(name: str, queries: list[str], time_range: str, language: str) -> Path:
    import cloudscraper

    from app.core.config import settings
    from app.packages import collect_news

    if settings.SEARCH_API != "brave":
        raise SystemExit(f"Recording supports SEARCH_API=brave only (got {settings.SEARCH_API}).")
    articles = collect_news.remove_duplicates_missing(collect_news.brave_search_articles(
        brave_search_api_key=settings.search_api_key.get_secret_value(),
        queries=queries, time_range=time_range, language=language,
    ))
    scraper = cloudscraper.create_scraper(browser={"browser": "chrome", "platform": "windows", "mobile": False})
    results = []
    for a in articles:
        content, ok = collect_news.fetch_article_content(a.link, scraper)
        results.append({
            "title": a.title, "link": a.link, "snippet": a.snippet,
            "published_at": a.published_at.isoformat() if a.published_at else None,
            "source": a.source, "article_language": a.article_language, "article_type": a.article_type,
            "content": content if ok else None, "fetch_error": None if ok else content,
        })
    path = sample_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "name": name, "recorded_at": datetime.now(UTC).isoformat(), "search_api": settings.SEARCH_API,
        "query_list": queries, "time_range": time_range, "language": language, "results": results,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


class SampleWeb:
    """Sample-backed replacements for collect_news.brave_search_articles / fetch_article_content."""

    def __init__(self, sample: dict):
        self.results = sample["results"]
        self.by_link = {r["link"]: r for r in self.results}

    def search(self, brave_search_api_key, queries, time_range="pd", language="en", logger=None, search_limit=None):
        from app.domain import Article

        return [Article(
            title=r["title"], link=r["link"], snippet=r["snippet"],
            published_at=datetime.fromisoformat(r["published_at"]) if r["published_at"] else None,
            source=r["source"], article_language=r["article_language"], article_type=r["article_type"],
        ) for r in self.results]

    def fetch(self, url, scraper, logger=None, try_time=0, error_msg=""):
        r = self.by_link.get(url)
        if r and r["content"]:
            return r["content"], True
        return (r or {}).get("fetch_error") or "failed: not in sample", False


# ---------------------------------------------------------------- baseline database

def prepare_baseline_db(source_conninfo: str, target_dbname: str = BASELINE_DB) -> str:
    """Drop and rebuild target_dbname: init.sql + migrations + keywords copied from the source DB."""
    import psycopg
    from psycopg.conninfo import conninfo_to_dict, make_conninfo

    from app.db.migrate import apply_migrations

    params = conninfo_to_dict(source_conninfo)
    if params.get("dbname") == target_dbname:
        raise SystemExit("The baseline database must differ from the main database.")
    target = make_conninfo(source_conninfo, dbname=target_dbname)
    with psycopg.connect(source_conninfo, autocommit=True) as admin:
        admin.execute(f'DROP DATABASE IF EXISTS "{target_dbname}" WITH (FORCE)')
        admin.execute(f'CREATE DATABASE "{target_dbname}"')
    with psycopg.connect(target, autocommit=True) as conn:
        conn.execute((ROOT_DIR / "sql" / "init.sql").read_text(encoding="utf-8"))
        apply_migrations(conn)
        cols = "id, source_id, label, definition, parent_id, synonyms, keyword_type, embedding"
        with psycopg.connect(source_conninfo) as src:
            # Parents first, so the path trigger can resolve every parent_id.
            rows = src.execute(f"SELECT {cols} FROM keywords ORDER BY nlevel(path)").fetchall()
        with conn.cursor() as cur, conn.transaction():
            cur.executemany(f"INSERT INTO keywords ({cols}) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)", rows)
    if not rows:
        raise SystemExit("The main database has no keywords. Run `uv run init-keywords` first.")
    return target


# ---------------------------------------------------------------- measurement

@dataclass
class RunMetrics:
    ok: bool = True
    error: str | None = None
    wall_seconds: float = 0.0
    stage_seconds: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    attempts: dict[str, list[int]] = field(default_factory=lambda: defaultdict(list))
    failed_calls: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    input_tokens: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    output_tokens: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    judger_scores: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))
    judger_failures: int = 0
    events: int = 0
    articles: int = 0


def _usage(raw) -> tuple[int, int]:
    usage = getattr(raw, "usage_metadata", None) or {}
    return int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))


_TIMER_LOCK = threading.Lock()


def _timed(fn, metrics: RunMetrics, stage: str):
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            with _TIMER_LOCK:  # event steps run on several threads; their stage time is summed, not wall time
                metrics.stage_seconds[stage] += time.perf_counter() - start
    return wrapper


def _recording_structured_client(original, metrics: RunMetrics):
    def wrapper(llm_client, model_source, schema, include_raw=True):
        inner = original(llm_client, model_source, schema, include_raw=include_raw)
        step = STEPS.get(schema.__name__, schema.__name__)

        class _Recorder:
            def invoke(self, messages, config=None):
                response = inner.invoke(messages, config=config) if config else inner.invoke(messages)
                i, o = _usage(response.get("raw"))
                metrics.input_tokens[step] += i
                metrics.output_tokens[step] += o
                return response
        return _Recorder()
    return wrapper


def _recording_invoke(original, metrics: RunMetrics, step_of):
    def wrapper(*args, **kwargs):
        step = step_of(kwargs.get("parse_fn") or args[2])
        try:
            result, attempts = original(*args, **kwargs)
        except Exception:
            metrics.failed_calls[step] += 1
            raise
        metrics.attempts[step].append(attempts)
        return result, attempts
    return wrapper


def _step_of_parse_fn(parse_fn) -> str:
    owner = getattr(parse_fn, "__self__", None)
    return STEPS.get(getattr(owner, "__name__", ""), "unknown")


def run_judgers(tasks, metrics: RunMetrics) -> None:
    """Run the queued judger tasks now, capturing each overall_score they post to Langfuse."""
    from langfuse import get_client

    from app.llm.evaluation import llm_judger

    real = get_client()

    class _ScoreCapture:
        def __getattr__(self, name):
            return getattr(real, name)

        def create_score(self, **kwargs):
            judger = kwargs["metadata"]["judger_name"]
            metrics.judger_scores[judger].append(float(kwargs["value"]))
            return real.create_score(**kwargs)

    for task in tasks:
        before = sum(len(v) for v in metrics.judger_scores.values())
        with mock.patch.object(llm_judger, "get_client", lambda: _ScoreCapture()):
            task.func(*task.args, **task.kwargs)
        if sum(len(v) for v in metrics.judger_scores.values()) == before:
            metrics.judger_failures += 1


def run_once(sample: dict, settings, embedding_model, tokenizer, logger) -> RunMetrics:
    from fastapi import BackgroundTasks

    from app.core import pipeline
    from app.llm import agent_runner
    from app.packages import collect_news

    metrics = RunMetrics()
    web = SampleWeb(sample)
    tasks = BackgroundTasks()
    with ExitStack() as stack:
        patch = stack.enter_context
        patch(mock.patch.object(collect_news, "brave_search_articles", web.search))
        patch(mock.patch.object(collect_news, "fetch_article_content", web.fetch))
        for name in STAGES:
            patch(mock.patch.object(pipeline, name, _timed(getattr(pipeline, name), metrics, name)))
        patch(mock.patch.object(agent_runner, "get_structured_output_client",
                                _recording_structured_client(agent_runner.get_structured_output_client, metrics)))
        patch(mock.patch.object(agent_runner, "invoke_with_retries",
                                _recording_invoke(agent_runner.invoke_with_retries, metrics, _step_of_parse_fn)))
        start = time.perf_counter()
        try:
            events = pipeline.article_event_pipeline(
                settings=settings, query_list=sample["query_list"], time_range=sample["time_range"],
                language=sample["language"], background_tasks=tasks, tokenizer=tokenizer,
                embedding_model=embedding_model, logger=logger,
            )
            metrics.events = len(events)
        except Exception as exc:  # noqa: BLE001 - a failed run is a data point, not a crash of the harness
            metrics.ok, metrics.error = False, f"{type(exc).__name__}: {exc}"
        metrics.wall_seconds = time.perf_counter() - start
    metrics.articles = len(sample["results"])
    run_judgers(tasks.tasks, metrics)
    return metrics


# ---------------------------------------------------------------- aggregation / report

def _dist(values: list[float]) -> dict | None:
    if not values:
        return None
    return {"n": len(values), "mean": round(statistics.fmean(values), 3), "median": round(statistics.median(values), 3),
            "min": round(min(values), 3), "max": round(max(values), 3)}


def event_stage_seconds(run: dict) -> float:
    """Wall time of the summary + keyword stage. Measured (`process_events`) since it was added to STAGES;
    for older results, the wall time minus the stages that ran one after another before it."""
    stages = run["stage_seconds"]
    if stages.get("process_events"):
        return stages["process_events"]
    return run["wall_seconds"] - sum(stages.get(s, 0.0) for s in SEQUENTIAL_STAGES)


def per_event(runs: list[dict]) -> dict:
    """Seconds per event, so builds that find different numbers of events can be compared."""
    ok = [r for r in runs if r["ok"] and r["events"]]
    return {
        "seconds_per_event": _dist([r["wall_seconds"] / r["events"] for r in ok]),
        "event_stage_seconds": _dist([event_stage_seconds(r) for r in ok]),
        "event_stage_seconds_per_event": _dist([event_stage_seconds(r) / r["events"] for r in ok]),
    }


def aggregate(runs: list[RunMetrics]) -> dict:
    steps = sorted({s for r in runs for s in (*r.attempts, *r.failed_calls, *r.input_tokens)})
    judgers = sorted({j for r in runs for j in r.judger_scores})
    return {
        "runs": len(runs),
        "failed_runs": sum(not r.ok for r in runs),
        "failure_rate": round(sum(not r.ok for r in runs) / len(runs), 3) if runs else None,
        "wall_seconds": _dist([r.wall_seconds for r in runs]),
        "stage_seconds": {s: _dist([r.stage_seconds.get(s, 0.0) for r in runs]) for s in STAGES},
        "events_per_run": _dist([r.events for r in runs if r.ok]),
        **per_event([asdict(r) for r in runs]),
        "steps": {s: {
            "attempts_per_call": _dist([a for r in runs for a in r.attempts.get(s, [])]),
            "failed_calls": sum(r.failed_calls.get(s, 0) for r in runs),
            "input_tokens_per_run": _dist([r.input_tokens.get(s, 0) for r in runs]),
            "output_tokens_per_run": _dist([r.output_tokens.get(s, 0) for r in runs]),
        } for s in steps},
        "judger_overall_score": {j: _dist([v for r in runs for v in r.judger_scores.get(j, [])]) for j in judgers},
        "judger_failures": sum(r.judger_failures for r in runs),
    }


def describe_config(settings) -> dict:
    def git(*args):
        try:
            return subprocess.check_output(["git", *args], cwd=ROOT_DIR, text=True).strip()
        except Exception:  # noqa: BLE001
            return None

    steps = {}
    for prefix in ("ARTICLE_EVENT_GROUPING", "EVENT_RESOLUTION", "EVENT_SUMMARY", "EVENT_KEYWORD_MATCHING"):
        steps[prefix.lower()] = {role.lower(): {
            "source": getattr(settings, f"{prefix}_{role}_SOURCE"),
            "model": getattr(settings, f"{prefix}_{role}_MODEL"),
            "prompt_version": getattr(settings, f"{prefix}_{role}_PROMPT_VERSION"),
        } for role in ("AGENT", "JUDGER")}
    return {
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain", "--", ".")),
        "embedding_model": settings.EMBEDDING_MODEL,
        "agent_temperature": settings.AGENT_TEMPERATURE,
        "judger_temperature": settings.JUDGER_TEMPERATURE,
        "agent_max_retries": settings.AGENT_MAX_RETRIES,
        "judger_max_retries": settings.JUDGER_MAX_RETRIES,
        "steps": steps,
    }


def print_summary(result: dict) -> None:
    agg = result["aggregate"]
    print(f"\nSample {result['sample']['name']} ({result['sample']['articles']} articles), {agg['runs']} run(s), "
          f"failure rate {agg['failure_rate']}")
    if agg["wall_seconds"]:
        w = agg["wall_seconds"]
        print(f"Latency: mean {w['mean']} s, median {w['median']} s, min {w['min']} s, max {w['max']} s")
    print(f"{'step':28} {'attempts/call':>14} {'in tok/run':>11} {'out tok/run':>12} {'failed':>7}")
    for step, s in agg["steps"].items():
        mean = lambda d: d["mean"] if d else "-"  # noqa: E731
        print(f"{step:28} {mean(s['attempts_per_call']):>14} {mean(s['input_tokens_per_run']):>11} "
              f"{mean(s['output_tokens_per_run']):>12} {s['failed_calls']:>7}")
    print(f"{'judger':32} {'mean':>6} {'n':>4}")
    for judger, d in agg["judger_overall_score"].items():
        print(f"{judger:32} {d['mean']:>6} {d['n']:>4}")
    print(f"Judger failures: {agg['judger_failures']}")


# ---------------------------------------------------------------- before / after comparison

def _config_changes(before: dict, after: dict, prefix: str = "") -> list[tuple[str, object, object]]:
    changes = []
    for key in sorted(set(before) | set(after)):
        b, a = before.get(key), after.get(key)
        if isinstance(b, dict) and isinstance(a, dict):
            changes += _config_changes(b, a, f"{prefix}{key}.")
        elif b != a:
            changes.append((f"{prefix}{key}", b, a))
    return changes


def comparison_rows(before: dict, after: dict) -> list[tuple[str, dict | None, dict | None]]:
    """(metric, before distribution, after distribution) for every metric in either aggregate."""
    b, a = before["aggregate"], after["aggregate"]
    rows = [("latency s (wall)", b["wall_seconds"], a["wall_seconds"])]
    for stage in sorted(set(b["stage_seconds"]) | set(a["stage_seconds"])):
        rows.append((f"latency s: {stage}", b["stage_seconds"].get(stage), a["stage_seconds"].get(stage)))
    rows.append(("events per run", b["events_per_run"], a["events_per_run"]))
    pb, pa = per_event(before.get("runs", [])), per_event(after.get("runs", []))  # recomputed: older results lack them
    rows.append(("latency s per event (wall / events)", pb["seconds_per_event"], pa["seconds_per_event"]))
    rows.append(("event stage s (summary + keywords, wall)", pb["event_stage_seconds"], pa["event_stage_seconds"]))
    rows.append(("event stage s per event", pb["event_stage_seconds_per_event"], pa["event_stage_seconds_per_event"]))
    for step in sorted(set(b["steps"]) | set(a["steps"])):
        bs, as_ = b["steps"].get(step, {}), a["steps"].get(step, {})
        for key, label in (("input_tokens_per_run", "in tokens/run"), ("output_tokens_per_run", "out tokens/run"),
                           ("attempts_per_call", "attempts/call")):
            rows.append((f"{step}: {label}", bs.get(key), as_.get(key)))
    for judger in sorted(set(b["judger_overall_score"]) | set(a["judger_overall_score"])):
        rows.append((f"{judger}: score", b["judger_overall_score"].get(judger),
                     a["judger_overall_score"].get(judger)))
    return rows


def overlaps(before: dict | None, after: dict | None) -> bool:
    """True when the after mean lies inside the before min..max: a change of that size is run-to-run noise."""
    return bool(before and after) and before["min"] <= after["mean"] <= before["max"]


def compare_results(before: dict, after: dict) -> str:
    out = []
    if before["sample"]["sha256"] != after["sample"]["sha256"]:
        out.append(f"WARNING: different samples ({before['sample']['name']} vs {after['sample']['name']}); "
                   "the numbers are not comparable.")
    for name, r in (("before", before), ("after", after)):
        c = r["config"]
        out.append(f"{name:6}: {r['measured_at'][:19]}  commit {str(c['git_commit'])[:7]}"
                   f"{' (dirty)' if c['git_dirty'] else ''}  runs {r['aggregate']['runs']}  "
                   f"failure rate {r['aggregate']['failure_rate']}  judger failures "
                   f"{r['aggregate']['judger_failures']}")
    changes = [c for c in _config_changes(before["config"], after["config"]) if c[0] not in ("git_commit", "git_dirty")]
    out.append("Config changes: " + ("none" if not changes else ""))
    out += [f"  {key}: {b} -> {a}" for key, b, a in changes]

    def cell(d):
        return f"{d['mean']:>10} ({d['min']}-{d['max']})" if d else f"{'-':>10}"

    out.append(f"\n{'metric':52} {'before mean (range)':>28} {'after mean (range)':>28} {'change':>8}")
    for metric, b, a in comparison_rows(before, after):
        if b and a and b["mean"]:
            pct = (a["mean"] - b["mean"]) / b["mean"] * 100
            change = f"{pct:+.0f}%" + ("" if overlaps(b, a) else " *")
        else:
            change = ""
        out.append(f"{metric:52} {cell(b):>28} {cell(a):>28} {change:>8}")
    out.append("\n* after mean is outside the before range (more than run-to-run noise on this sample).")
    return "\n".join(out)


def run_baseline(sample_name: str, runs: int, use_langfuse: bool = True) -> Path:
    import psycopg
    from langchain_huggingface import HuggingFaceEmbeddings
    from langfuse import get_client

    from app.core import config
    from app.llm.tokenizer import TokenizerWrapper
    from app.packages import get_logger
    from app.packages.observability import init_langfuse

    path = sample_path(sample_name)
    if not path.is_file():
        raise SystemExit(f"No sample at {path}. Record one with `uv run baseline record`.")
    sample = json.loads(path.read_text(encoding="utf-8"))
    settings = config.settings
    logger = get_logger("baseline")
    lf = None
    if use_langfuse:  # before the embedding model loads and the replay spends money
        lf = baseline_langfuse.preflight(settings, init_langfuse)
    else:
        init_langfuse()
    embedding_model = HuggingFaceEmbeddings(
        model_name=settings.EMBEDDING_MODEL,
        encode_kwargs={"normalize_embeddings": True, "batch_size": settings.EMBEDDING_BATCH_SIZE},
    )
    tokenizer = TokenizerWrapper(settings.EVENT_SUMMARY_AGENT_MODEL, settings.EVENT_SUMMARY_AGENT_SOURCE, logger)
    source_conninfo = settings.pg_connection_string

    all_runs = []
    outcomes = []
    links = [r["link"] for r in sample["results"]]
    original_db = settings.POSTGRES_DB
    try:
        for i in range(1, runs + 1):
            prepare_baseline_db(source_conninfo)
            settings.POSTGRES_DB = BASELINE_DB  # connect_to_postgres() reads the global settings
            print(f"Run {i}/{runs} ...", flush=True)
            all_runs.append(run_once(sample, settings, embedding_model, tokenizer, logger))
            if lf:  # read before the next run rebuilds the database
                with psycopg.connect(settings.pg_connection_string) as conn:
                    outcomes.append(baseline_langfuse.article_outcomes(conn, links))
            settings.POSTGRES_DB = original_db
    finally:
        settings.POSTGRES_DB = original_db
        get_client().flush()

    now = datetime.now(UTC)
    result = {
        "measured_at": now.isoformat(),
        "sample": {"name": sample_name, "sha256": file_sha256(path), "recorded_at": sample["recorded_at"],
                   "query_list": sample["query_list"], "time_range": sample["time_range"],
                   "articles": len(sample["results"]),
                   "articles_with_content": sum(1 for r in sample["results"] if r["content"])},
        "config": describe_config(settings),
        "aggregate": aggregate(all_runs),
        "runs": [{**asdict(r)} for r in all_runs],
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = f"{now:%Y%m%dT%H%M%SZ}"
    out = RESULTS_DIR / f"{stamp}-{sample_name}.json"
    out.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    print_summary(result)
    print(f"\nWrote {out}")
    if lf:
        try:
            recorded = baseline_langfuse.record_baseline(
                lf, sample_name=sample_name, sample=sample, result=result, runs=all_runs, outcomes=outcomes,
                settings=settings, result_file=str(out), stamp=stamp)
        except Exception as exc:
            raise SystemExit(f"Recording the experiment in Langfuse failed after the replay: "
                             f"{type(exc).__name__}: {exc}\nThe local result {out} was written.") from exc
        print(f"Recorded {len(recorded)} Langfuse run(s) in dataset {baseline_langfuse.dataset_name(sample_name)}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    rec = sub.add_parser("record", help="record a search + fetch sample (no LLM calls)")
    rec.add_argument("--name", required=True)
    rec.add_argument("--query", action="append", required=True, help="repeat for several queries")
    rec.add_argument("--time-range", default="pd", choices=["pd", "pw", "pm", "py"])
    rec.add_argument("--language", default="en")
    run = sub.add_parser("run", help="replay a sample through the pipeline with live LLMs")
    run.add_argument("--sample", required=True)
    run.add_argument("--runs", type=int, default=3)
    run.add_argument("--no-langfuse", action="store_true",
                     help="do not record the run as a Langfuse experiment (default: record it, and fail early "
                          "if Langfuse is not configured or reachable)")
    cmp = sub.add_parser("compare", help="compare two result files (before, after)")
    cmp.add_argument("before", type=Path)
    cmp.add_argument("after", type=Path)
    args = parser.parse_args()

    if args.command == "compare":
        load = lambda p: json.loads(p.read_text(encoding="utf-8"))  # noqa: E731
        print(compare_results(load(args.before), load(args.after)))
    elif args.command == "record":
        path = record_sample(args.name, args.query, args.time_range, args.language)
        sample = json.loads(path.read_text(encoding="utf-8"))
        with_content = sum(1 for r in sample["results"] if r["content"])
        print(f"Recorded {len(sample['results'])} articles ({with_content} with content) to {path}")
    else:
        run_baseline(args.sample, args.runs, use_langfuse=not args.no_langfuse)


if __name__ == "__main__":
    main()
