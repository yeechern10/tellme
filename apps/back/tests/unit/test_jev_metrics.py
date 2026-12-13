import math

import pytest

from tools.jev_experiment.metrics import (
    LEVELS,
    constant_baseline,
    cross_entropy,
    ece,
    expected_score,
    judger_metrics,
    soft_target,
    spearman,
)


def test_levels_are_the_six_rubric_anchors():
    assert LEVELS == (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)


@pytest.mark.parametrize("score, expected", [
    (1.0, [0, 0, 0, 0, 0, 1]),
    (0.0, [1, 0, 0, 0, 0, 0]),
    (0.8, [0, 0, 0, 0, 1, 0]),
    (0.9, [0, 0, 0, 0, 0.5, 0.5]),     # between two anchors: split, not rounded either way
    (0.85, [0, 0, 0, 0, 0.75, 0.25]),
    (0.95, [0, 0, 0, 0, 0.25, 0.75]),
])
def test_soft_target_splits_between_neighbouring_levels(score, expected):
    assert soft_target(score) == pytest.approx(expected)
    assert sum(soft_target(score)) == pytest.approx(1.0)
    # the target's expected value is the raw score: nothing is lost
    assert expected_score(soft_target(score)) == pytest.approx(score)


@pytest.mark.parametrize("score", [-0.1, 1.1, float("nan")])
def test_soft_target_rejects_out_of_range(score):
    with pytest.raises(ValueError):
        soft_target(score)


def test_cross_entropy_is_zero_for_a_perfect_one_hot_and_clips_zero_probabilities():
    assert cross_entropy([0, 0, 0, 0, 0, 1], [0, 0, 0, 0, 0, 1]) == pytest.approx(0.0, abs=1e-9)
    assert math.isfinite(cross_entropy([1, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 1]))
    assert cross_entropy([0, 0, 0, 0, 0.5, 0.5], [0, 0, 0, 0, 0.5, 0.5]) == pytest.approx(math.log(2))


def test_spearman_handles_ties_and_constant_input():
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert spearman([1, 1, 2, 2], [1, 1, 2, 2]) == pytest.approx(1.0)
    assert spearman([1, 1, 1], [1, 2, 3]) is None  # undefined, not 0 or NaN


def test_ece_is_zero_when_confidence_matches_hit_rate():
    # confident and right every time
    assert ece([[0, 0, 0, 0, 0, 1]] * 4, [[0, 0, 0, 0, 0, 1]] * 4) == pytest.approx(0.0)
    # 100% confident, always wrong
    assert ece([[0, 0, 0, 0, 0, 1]] * 4, [[1, 0, 0, 0, 0, 0]] * 4) == pytest.approx(1.0)


def test_constant_baseline_predicts_the_mean_target_and_mean_score():
    scores = [1.0, 0.8, 0.9]
    probs, mean = constant_baseline(scores)
    assert mean == pytest.approx(0.9)
    assert probs == pytest.approx([0, 0, 0, 0, (1 + 0.5) / 3, (1 + 0.5) / 3])


def test_judger_metrics_against_gemma():
    scores = [1.0, 0.8, 0.9, 0.6]
    perfect = [soft_target(s) for s in scores]
    m = judger_metrics(perfect, scores)
    assert m["n"] == 4
    assert m["mae"] == pytest.approx(0.0, abs=1e-9)
    assert m["spearman"] == pytest.approx(1.0)
    flat = [[1 / 6] * 6 for _ in scores]
    worse = judger_metrics(flat, scores)
    assert worse["cross_entropy"] > m["cross_entropy"]
    assert worse["mae"] > 0
    assert worse["spearman"] is None
