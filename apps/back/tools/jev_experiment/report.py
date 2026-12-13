"""Judger report: Jev vs gemma, beside a constant baseline and gemma's own rerun. Agreement, not accuracy."""

import json
import statistics
from collections import defaultdict
from pathlib import Path

from .metrics import constant_baseline, judger_metrics, score_pair_metrics


def read_jsonl(path: Path) -> list[dict]:
    """Records of a results file, the last one per score_id (failed rows are retried by appending)."""
    if not path.exists():
        return []
    latest: dict[str, dict] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                latest[r["score_id"]] = r
    return list(latest.values())


def _group_key(r: dict) -> str:
    return f"{r['judger_name']} {r['judger_prompt_version']}"


def summarize(predictions: list[dict], reruns: list[dict]) -> dict:
    ok = [p for p in predictions if "probs" in p]
    errors: dict[str, int] = defaultdict(int)
    for p in predictions:
        if "error" in p:
            errors[p["error"]] += 1
    rerun_by_id = {r["score_id"]: r for r in reruns if r.get("judge_score") is not None}

    groups: dict[str, list[dict]] = defaultdict(list)
    for p in ok:
        groups[_group_key(p)].append(p)
    groups["ALL"] = ok

    out = {}
    for key, rows in sorted(groups.items()):
        if not rows:
            continue
        scores = [r["gemma_score"] for r in rows]
        probs = [r["probs"] for r in rows]
        const_probs, const_mean = constant_baseline(scores)
        entry = {
            "jev": judger_metrics(probs, scores),
            "constant": {k: v for k, v in judger_metrics([const_probs] * len(rows), scores).items()
                         if k in ("n", "cross_entropy", "mae")} | {"predicts": round(const_mean, 3)},
        }
        paired = [r for r in rows if r["score_id"] in rerun_by_id]
        if paired:
            gemma = [r["gemma_score"] for r in paired]
            entry["gemma_rerun_vs_gemma"] = score_pair_metrics([rerun_by_id[r["score_id"]]["judge_score"]
                                                                for r in paired], gemma)
            entry["jev_vs_gemma_same_rows"] = score_pair_metrics([r["expected_score"] for r in paired], gemma)
        latencies = [r["latency_s"] for r in rows if r.get("latency_s") is not None]
        if latencies:
            entry["latency_s"] = {"mean": round(statistics.mean(latencies), 3),
                                  "median": round(statistics.median(latencies), 3), "max": round(max(latencies), 3)}
        entry["agent_input_cut"] = sum(1 for r in rows if r.get("agent_input_cut"))
        out[key] = entry
    return {"groups": out, "errors": dict(errors), "predictions": len(predictions), "reruns": len(reruns),
            "reruns_failed": sum(1 for r in reruns if r.get("judge_score") is None)}


def _f(v, digits=3):
    return "-" if v is None else f"{v:.{digits}f}"


def render(summary: dict) -> str:
    lines = ["Judger: agreement with gemma (gemma is the label, not ground truth)", ""]
    head = (f"{'judger / version':44} {'n':>4} {'CE jev':>7} {'CE const':>8} {'MAE jev':>8} {'MAE const':>9} "
            f"{'rho jev':>7} {'lvl agr':>7} {'ECE':>6} | {'n rerun':>7} {'MAE g-g':>7} {'MAE j-g':>7} "
            f"{'rho g-g':>7} {'rho j-g':>7} | {'s/call':>6}")
    lines += [head, "-" * len(head)]
    for key, e in summary["groups"].items():
        j, c = e["jev"], e["constant"]
        gg, jg = e.get("gemma_rerun_vs_gemma") or {}, e.get("jev_vs_gemma_same_rows") or {}
        lines.append(
            f"{key:44} {j['n']:>4} {_f(j['cross_entropy']):>7} {_f(c['cross_entropy']):>8} {_f(j['mae']):>8} "
            f"{_f(c['mae']):>9} {_f(j['spearman'], 2):>7} {_f(j['level_agreement'], 2):>7} {_f(j['ece']):>6} | "
            f"{gg.get('n', 0):>7} {_f(gg.get('mae')):>7} {_f(jg.get('mae')):>7} {_f(gg.get('spearman'), 2):>7} "
            f"{_f(jg.get('spearman'), 2):>7} | {_f((e.get('latency_s') or {}).get('mean'), 1):>6}")
    lines += [
        "",
        "CE: cross-entropy against gemma's score split between the two nearest rubric levels (lower is better).",
        "const: always predict the dataset's mean (fitted on these rows). Jev is useful only if clearly below it.",
        "g-g: gemma rerun vs the original gemma score (the label's own noise); j-g: Jev on the same rows.",
        "rho: Spearman rank correlation; lvl agr: gemma's mass on Jev's top level; ECE over Jev's top level.",
        f"predictions {summary['predictions']}, errors {summary['errors'] or 'none'}, "
        f"reruns {summary['reruns']} ({summary['reruns_failed']} failed)",
    ]
    return "\n".join(lines)


def compare_to_reference(predictions: list[dict], reference: list[dict]) -> dict:
    """On the rows the reference judge scored: Jev vs the reference (as a distribution and as its expected score),
    gemma vs the reference, and a constant baseline fitted to the reference. Agreement with that judge, not
    accuracy."""
    ref = {r["score_id"]: r["judge_score"] for r in reference if r.get("judge_score") is not None}
    jev = {p["score_id"]: p for p in predictions if "probs" in p}
    rows = [r for r in reference if r["score_id"] in ref]
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[_group_key(r)].append(r)
    groups["ALL"] = rows
    out = {}
    for key, rs in sorted(groups.items()):
        if not rs:
            continue
        ref_scores = [ref[r["score_id"]] for r in rs]
        entry = {"n": len(rs), "ref_mean": round(statistics.mean(ref_scores), 3),
                 "gemma_mean": round(statistics.mean(r["gemma_score"] for r in rs), 3),
                 "gemma_vs_ref": score_pair_metrics([r["gemma_score"] for r in rs], ref_scores)}
        with_jev = [r for r in rs if r["score_id"] in jev]
        if with_jev:
            j_ref = [ref[r["score_id"]] for r in with_jev]
            probs = [jev[r["score_id"]]["probs"] for r in with_jev]
            const_probs, const_mean = constant_baseline(j_ref)
            entry["jev_vs_ref"] = judger_metrics(probs, j_ref)
            entry["constant_vs_ref"] = {k: v for k, v in judger_metrics([const_probs] * len(with_jev), j_ref).items()
                                        if k in ("n", "cross_entropy", "mae")} | {"predicts": round(const_mean, 3)}
            entry["gemma_vs_ref_same_rows"] = score_pair_metrics([r["gemma_score"] for r in with_jev], j_ref)
        out[key] = entry
    failed = sum(1 for r in reference if r.get("judge_score") is None)
    return {"groups": out, "reference_rows": len(reference), "reference_failed": failed,
            "jev_missing": sum(1 for r in rows if r["score_id"] not in jev)}


def render_reference(comparison: dict, ref_name: str) -> str:
    lines = [f"Judger: agreement with {ref_name} (the reference judge; not ground truth)", ""]
    head = (f"{'judger / version':44} {'n':>4} {'ref mean':>8} {'gemma mean':>10} | {'MAE gemma':>9} "
            f"{'rho gemma':>9} | {'n jev':>5} {'MAE jev':>7} {'rho jev':>7} {'CE jev':>7} {'CE const':>8} "
            f"{'MAE const':>9}")
    lines += [head, "-" * len(head)]
    for key, e in comparison["groups"].items():
        g = e["gemma_vs_ref"]
        j, c = e.get("jev_vs_ref") or {}, e.get("constant_vs_ref") or {}
        lines.append(
            f"{key:44} {e['n']:>4} {_f(e['ref_mean']):>8} {_f(e['gemma_mean']):>10} | {_f(g['mae']):>9} "
            f"{_f(g['spearman'], 2):>9} | {j.get('n', 0):>5} {_f(j.get('mae')):>7} {_f(j.get('spearman'), 2):>7} "
            f"{_f(j.get('cross_entropy')):>7} {_f(c.get('cross_entropy')):>8} {_f(c.get('mae')):>9}")
    lines += [
        "",
        "MAE/rho gemma: gemma's original score vs the reference. jev: Jev's expected score (MAE, rho) and level",
        "distribution (CE, against the reference split between its two nearest levels). const: the reference's mean.",
        f"reference rows {comparison['reference_rows']} ({comparison['reference_failed']} failed), "
        f"rows without a Jev prediction {comparison['jev_missing']}",
    ]
    return "\n".join(lines)
