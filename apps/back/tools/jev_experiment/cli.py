"""Offline Jev experiment (judgers). Plan: .agent/plans/2026-12-13-jev-experiment.md

Every run except `--fake` is traced in Langfuse: the rows are items of the Langfuse dataset `jev-judger/<dataset>`
and each run is an experiment on it (see tracing.py). The original gemma `overall_score` scores are never written.

  uv run jev-exp export --name judged-2026-12-13 [--since 2026-12-04]
      Pull judged agent calls (agent input, DeepSeek output, gemma overall_score) from Langfuse into
      experiments/jev/datasets/<name>.jsonl (git-ignored: it holds article text). No LLM calls.

  uv sync --group jev
  uv run jev-exp run --dataset judged-2026-12-13 [--n 300 --seed 13] [--release 0.8b-v3] [--step ...] [--limit 5]
      Ask the local Jev-style model each judger's question. Predictions are cached in
      results/<dataset>.<release>.predictions.jsonl (an earlier run's predictions are reused, marked `cached`);
      the experiment's records go to results/<dataset>.<sample>.jev-<release>.jsonl.

  uv run jev-exp judge --dataset judged-2026-12-13 --n 300 --source openai --model gpt-6-sol --effort none
      Re-judge a sample with another LLM judge (same rubric, input fitting and parsing as the background judgers).
      PAID for openai/deepseek. gemma's noise floor: --source ollama --model gemma4:e4b --temperature 1.0.
      Records: results/<dataset>.<sample>.<judge>.jsonl.

  uv run jev-exp report --dataset judged-2026-12-13 [--release 0.8b-v3] [--ref openai-gpt-6-sol-none-t0 --n 300]
      Print agreement tables (with gemma; with the reference judge if given), save
      results/<timestamp>-<dataset>.<release>.json and post the aggregates as experiment scores in Langfuse.
"""

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from app.core.paths import ROOT_DIR

from .backend import DEFAULT_RELEASE

EXPERIMENT_DIR = ROOT_DIR / "experiments" / "jev"
DATASETS_DIR = EXPERIMENT_DIR / "datasets"
RESULTS_DIR = EXPERIMENT_DIR / "results"
EXPERIMENT_NAME = "jev judger agreement"


def dataset_path(name: str) -> Path:
    return DATASETS_DIR / f"{name}.jsonl"


def predictions_path(dataset: str, release: str) -> Path:
    return RESULTS_DIR / f"{dataset}.{release}.predictions.jsonl"


def sample_tag(n: int | None, seed: int, step: str | None = None, limit: int | None = None) -> str:
    tag = f"s{n}-seed{seed}" if n else "all"
    if step:
        tag += f"-{step}"
    if limit:
        tag += f"-limit{limit}"
    return tag


def records_path(dataset: str, tag: str, run: str) -> Path:
    return RESULTS_DIR / f"{dataset}.{tag}.{run}.jsonl"


def _load_dataset(name: str, step: str | None = None) -> list[dict]:
    from .export import read_jsonl

    path = dataset_path(name)
    if not path.is_file():
        raise SystemExit(f"No dataset at {path}. Create it with `uv run jev-exp export --name {name}`.")
    rows = [r for r in read_jsonl(path) if step is None or r["step"] == step]
    rows.sort(key=lambda r: r["score_id"])
    return rows


def _select(args) -> tuple[list[dict], str]:
    from .judges import sample_rows

    rows = _load_dataset(args.dataset, getattr(args, "step", None))
    if args.n:
        rows = sample_rows(rows, args.n, args.seed)
    limit = getattr(args, "limit", None)
    if limit:
        rows = rows[:limit]
    return rows, sample_tag(args.n, args.seed, getattr(args, "step", None), limit)


def _langfuse():
    from langfuse import get_client

    from app.packages.observability import init_langfuse

    init_langfuse()
    return get_client()


def cmd_export(args) -> None:
    from .export import ExportStats, export_rows, write_jsonl

    lf = _langfuse()
    since = datetime.fromisoformat(args.since).replace(tzinfo=UTC) if args.since else None
    stats = ExportStats()
    path = dataset_path(args.name)
    n = write_jsonl(export_rows(lf.api, since=since, stats=stats), path)
    print(json.dumps(stats.as_dict(), indent=2))
    print(f"{n} rows -> {path}")


def cmd_run(args) -> None:
    from . import judger_task, tracing
    from .backend import JevStyleBackend

    rows, tag = _select(args)
    backend = JevStyleBackend(args.release, fake=args.fake, device=args.device)
    try:
        if args.fake:  # plumbing check only: not traced, separate cache
            out = predictions_path(args.dataset, "fake")
            print(f"{len(rows)} rows, fake backend -> {out}")
            print(f"{judger_task.run(rows, backend, out)} new predictions")
            return
        lf = _langfuse()
        cache_path = predictions_path(args.dataset, args.release)
        cache = {r["score_id"]: r for r in tracing.read_records(cache_path) if "probs" in r}
        items = tracing.sync_dataset(lf, args.dataset, rows)
        out = records_path(args.dataset, tag, f"jev-{args.release}")
        print(f"{len(rows)} rows ({tag}), {sum(r['score_id'] in cache for r in rows)} already predicted, "
              f"backend {backend.name} -> {out}")
        result = tracing.run_traced(
            lf, dataset=args.dataset, rows=rows, items=items, experiment_name=EXPERIMENT_NAME,
            run_name=f"jev-style {args.release} | {tag}",
            description="Local Jev-style decision model: a Score question over the judger rubric's six anchor "
                        "levels. Expected output: gemma's overall_score.",
            metadata={"judge": f"jev-style-{args.release}", "sample": tag, "dataset": args.dataset},
            task=lambda row: judger_task.predict_traced(row, backend, cache, cache_path, lf, args.release),
            evaluator=tracing.jev_evaluator, out=out)
        lf.flush()
        print(f"{result['n']} rows traced; experiment {result['run_name']}: {result.get('experiment_url') or '-'}")
    finally:
        backend.close()


def cmd_judge(args) -> None:
    from langfuse.langchain import CallbackHandler

    from app.core.config import settings
    from app.packages import get_logger

    from . import judges, tracing

    spec = judges.JudgeSpec(source=args.source, model=args.model,
                            temperature=None if args.effort not in (None, "none") else args.temperature,
                            effort=args.effort, max_retries=args.max_retries, timeout=settings.LLM_TIMEOUT_SECONDS,
                            num_ctx=settings.OLLAMA_NUM_CTX)
    rows, tag = _select(args)
    logger = get_logger("jev_experiment")
    context = spec.context_tokens(logger)
    chars = sum(len(r["agent_input"]) + len(r["agent_output"]) for r in rows)
    out = records_path(args.dataset, tag, spec.slug)
    print(f"{len(rows)} rows ({tag}), judge {spec.slug}, context {context} tokens, "
          f"~{chars // 3 + 1500 * len(rows):,} input tokens -> {out}")
    api_key = settings._get_api_key(spec.source).get_secret_value()
    client = judges.make_client(spec, api_key)
    lf = _langfuse()
    items = tracing.sync_dataset(lf, args.dataset, rows)
    result = tracing.run_traced(
        lf, dataset=args.dataset, rows=rows, items=items, experiment_name=EXPERIMENT_NAME,
        run_name=f"{spec.slug} | {tag}",
        description=f"LLM judge {spec.source}/{spec.model} (effort {spec.effort}, temperature {spec.temperature}) "
                    "with the row's judger rubric, input fitting and parsing. Expected output: gemma's overall_score.",
        metadata={"judge": spec.slug, "sample": tag, "dataset": args.dataset},
        task=lambda row: judges.judge_row(row, spec, client, context, callback_handler=CallbackHandler(),
                                          traced=True, logger=logger),
        evaluator=tracing.judge_evaluator, out=out)
    lf.flush()
    print(f"{result['n']} rows judged; experiment {result['run_name']}: {result.get('experiment_url') or '-'}")


def cmd_report(args) -> None:
    from . import tracing
    from .report import compare_to_reference, read_jsonl, render, render_reference, summarize

    preds = read_jsonl(predictions_path(args.dataset, args.release))
    if not preds:
        raise SystemExit(f"No predictions at {predictions_path(args.dataset, args.release)}; run `jev-exp run` first.")
    tag = sample_tag(args.n, args.seed)
    noise = read_jsonl(records_path(args.dataset, tag, args.noise)) if args.noise else []
    summary = summarize(preds, noise)
    print(render(summary))
    result = {"dataset": args.dataset, "release": args.release, **summary}
    lf = None if args.no_langfuse else _langfuse()
    posted = 0
    if args.ref:
        ref_path = records_path(args.dataset, tag, args.ref)
        reference = read_jsonl(ref_path)
        if not reference:
            raise SystemExit(f"No reference records at {ref_path}; run `jev-exp judge` first.")
        comparison = compare_to_reference(preds, reference)
        print("\n" + render_reference(comparison, args.ref))
        result |= {"reference": args.ref, "sample": tag, "vs_reference": comparison}
        if lf:
            posted += _post_reference_scores(lf, tracing, comparison["groups"].get("ALL") or {}, args, tag)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    result["created"] = stamp
    out = RESULTS_DIR / f"{stamp}-{args.dataset}.{args.release}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    if lf:
        lf.flush()
        print(f"\n{posted} experiment-level scores posted to Langfuse")
    print(f"-> {out}")


def _post_reference_scores(lf, tracing, overall: dict, args, tag: str) -> int:
    """Aggregates on the reference sample, on the experiments they describe (deterministic score ids)."""
    comment = f"jev-exp report, reference {args.ref}, sample {tag}"
    n = 0
    ref_exp = tracing.experiment_id(lf, args.dataset, f"{args.ref} | {tag}")
    g = overall.get("gemma_vs_ref") or {}
    n += tracing.post_run_scores(lf, ref_exp, {
        "ref_mean_score": overall.get("ref_mean"), "gemma_mean_score": overall.get("gemma_mean"),
        "gemma_vs_ref_mae": g.get("mae"), "gemma_vs_ref_spearman": g.get("spearman")}, comment)
    j, c = overall.get("jev_vs_ref"), overall.get("constant_vs_ref") or {}
    if j:
        jev_exp = tracing.experiment_id(lf, args.dataset, f"jev-style {args.release} | {tag}")
        n += tracing.post_run_scores(lf, jev_exp, {
            "jev_vs_ref_mae": j.get("mae"), "jev_vs_ref_spearman": j.get("spearman"),
            "jev_vs_ref_cross_entropy": j.get("cross_entropy"), "constant_vs_ref_cross_entropy": c.get("cross_entropy"),
            "constant_vs_ref_mae": c.get("mae"), "jev_mean_expected_score": j.get("mean_expected_score")}, comment)
    return n


def _add_sample_args(p, n_default=None) -> None:
    p.add_argument("--n", type=int, default=n_default, help="seeded sample of about N rows, spread over steps")
    p.add_argument("--seed", type=int, default=13)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("export", help="pull judged agent calls from Langfuse")
    p.add_argument("--name", required=True)
    p.add_argument("--since", help="ISO date; scores from this day on")
    p.set_defaults(fn=cmd_export)

    p = sub.add_parser("run", help="ask Jev the judger question on each row (traced in Langfuse)")
    p.add_argument("--dataset", required=True)
    _add_sample_args(p)
    p.add_argument("--release", default=DEFAULT_RELEASE)
    p.add_argument("--device", help="torch device, e.g. cpu")
    p.add_argument("--step", help="only this pipeline step, e.g. event_summary")
    p.add_argument("--limit", type=int)
    p.add_argument("--fake", action="store_true", help="jev-style's hash-based fake model (plumbing check only)")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("judge", help="re-judge a sample with another LLM judge (traced in Langfuse; may be PAID)")
    p.add_argument("--dataset", required=True)
    _add_sample_args(p, n_default=300)
    p.add_argument("--source", required=True, choices=["openai", "deepseek", "ollama"])
    p.add_argument("--model", required=True)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--effort", help="openai reasoning effort (none, low, ...); temperature applies only at none")
    p.add_argument("--max-retries", type=int, default=3)
    p.add_argument("--step", help="only this pipeline step")
    p.add_argument("--limit", type=int, help="first N rows of the sample (smoke test)")
    p.set_defaults(fn=cmd_judge)

    p = sub.add_parser("report", help="agreement tables; saves a metrics-only result file, posts experiment scores")
    p.add_argument("--dataset", required=True)
    p.add_argument("--release", default=DEFAULT_RELEASE)
    p.add_argument("--ref", help="reference judge slug, e.g. openai-gpt-6-sol-none-t0")
    p.add_argument("--noise", help="judge slug of a gemma rerun on the same sample, e.g. ollama-gemma4-e4b-t1")
    _add_sample_args(p, n_default=300)
    p.add_argument("--no-langfuse", action="store_true", help="don't post the aggregates")
    p.set_defaults(fn=cmd_report)

    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
