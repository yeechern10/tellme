"""Agreement metrics between a probabilistic judger (Jev) and gemma's single score.

gemma answers one number in [0, 1]; Jev answers a probability for each of the six rubric levels. gemma's number is
turned into a *soft* target over the levels: a score between two anchors is split between them by distance
(0.9 -> half 0.8, half 1.0). Rounding would be arbitrary for 0.9, gemma's most common score, and the soft target
keeps the raw score as its expected value.
"""

import math
from collections.abc import Sequence

import numpy as np

LEVELS: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
_STEP = 0.2
_EPS = 1e-12


def soft_target(score: float) -> list[float]:
    if not (isinstance(score, (int, float)) and math.isfinite(score) and 0.0 <= score <= 1.0):
        raise ValueError(f"score must be a finite number in [0, 1], got {score!r}")
    position = round(score / _STEP, 9)  # 0.6 / 0.2 must be 3, not 2.9999999999999996
    lo = min(int(math.floor(position)), len(LEVELS) - 1)
    weight = position - lo
    target = [0.0] * len(LEVELS)
    target[lo] = 1.0 - weight
    if weight > 0:
        target[lo + 1] = weight
    return target


def expected_score(probs: Sequence[float]) -> float:
    return float(sum(p * level for p, level in zip(probs, LEVELS, strict=True)))


def cross_entropy(probs: Sequence[float], target: Sequence[float]) -> float:
    return float(-sum(t * math.log(max(p, _EPS)) for p, t in zip(probs, target, strict=True) if t > 0))


def _ranks(values: Sequence[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    order = arr.argsort(kind="mergesort")
    ranks = np.empty(len(arr))
    ranks[order] = np.arange(len(arr), dtype=float)
    for v in np.unique(arr):  # average ranks over ties
        tied = arr == v
        ranks[tied] = ranks[tied].mean()
    return ranks


def spearman(a: Sequence[float], b: Sequence[float]) -> float | None:
    """Rank correlation, or None when either side is constant (undefined)."""
    if len(a) != len(b):
        raise ValueError("length mismatch")
    if len(a) < 2:
        return None
    ra, rb = _ranks(a), _ranks(b)
    if ra.std() == 0 or rb.std() == 0:
        return None
    return float(np.corrcoef(ra, rb)[0, 1])


def ece(probs: Sequence[Sequence[float]], targets: Sequence[Sequence[float]], bins: int = 6) -> float:
    """Expected calibration error of the top level: confidence = its probability, hit = the target's mass on it."""
    conf, hit = [], []
    for p, t in zip(probs, targets, strict=True):
        top = int(np.argmax(p))
        conf.append(float(p[top]))
        hit.append(float(t[top]))
    conf_a, hit_a = np.asarray(conf), np.asarray(hit)
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for i in range(bins):
        last = i == bins - 1
        mask = (conf_a >= edges[i]) & ((conf_a <= edges[i + 1]) if last else (conf_a < edges[i + 1]))
        if mask.any():
            total += mask.sum() / len(conf_a) * abs(conf_a[mask].mean() - hit_a[mask].mean())
    return float(total)


def constant_baseline(scores: Sequence[float]) -> tuple[list[float], float]:
    """Always predict the dataset's mean soft target (for cross-entropy) and mean score (for MAE). Fitted on the
    same rows it is scored on, so it is a slightly optimistic floor."""
    targets = np.asarray([soft_target(s) for s in scores])
    return targets.mean(axis=0).tolist(), float(np.mean(scores))


def judger_metrics(probs: Sequence[Sequence[float]], scores: Sequence[float]) -> dict:
    """Agreement of per-level probabilities with gemma's raw scores."""
    if len(probs) != len(scores):
        raise ValueError("length mismatch")
    targets = [soft_target(s) for s in scores]
    expected = [expected_score(p) for p in probs]
    return {
        "n": len(scores),
        "cross_entropy": float(np.mean([cross_entropy(p, t) for p, t in zip(probs, targets, strict=True)])),
        "mae": float(np.mean([abs(e - s) for e, s in zip(expected, scores, strict=True)])),
        "spearman": spearman(expected, scores),
        # target mass on the predicted level: 1.0 when the top level is exactly gemma's level
        "level_agreement": float(np.mean([t[int(np.argmax(p))] for p, t in zip(probs, targets, strict=True)])),
        "ece": ece(probs, targets),
        "mean_expected_score": float(np.mean(expected)),
        "mean_gemma_score": float(np.mean(scores)),
    }


def score_pair_metrics(a: Sequence[float], b: Sequence[float]) -> dict:
    """Agreement between two point scores on the same rows (gemma vs its own rerun, or Jev's expected score)."""
    return {
        "n": len(a),
        "mae": float(np.mean(np.abs(np.asarray(a) - np.asarray(b)))) if a else None,
        "spearman": spearman(a, b),
    }
