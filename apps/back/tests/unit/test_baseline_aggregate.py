from tools.baseline import RunMetrics, aggregate, compare_results, overlaps


def test_aggregate_reports_distributions_and_failure_rate():
    ok = RunMetrics(wall_seconds=10.0, events=2)
    ok.attempts["event_summary"] += [1, 3]
    ok.input_tokens["event_summary"] = 1000
    ok.judger_scores["event_summary_judger"] += [0.5, 0.7]
    failed = RunMetrics(ok=False, error="boom", wall_seconds=20.0)
    failed.failed_calls["event_summary"] = 1

    agg = aggregate([ok, failed])

    assert agg["runs"] == 2 and agg["failed_runs"] == 1 and agg["failure_rate"] == 0.5
    assert agg["wall_seconds"]["mean"] == 15.0
    assert agg["events_per_run"] == {"n": 1, "mean": 2, "median": 2, "min": 2, "max": 2}
    step = agg["steps"]["event_summary"]
    assert step["attempts_per_call"]["mean"] == 2.0
    assert step["failed_calls"] == 1
    assert step["input_tokens_per_run"]["mean"] == 500.0
    assert agg["judger_overall_score"]["event_summary_judger"]["mean"] == 0.6


def _result(sha, commit, temperature, wall, score):
    run = RunMetrics(wall_seconds=wall, events=3)
    run.judger_scores["event_summary_judger"] += [score]
    return {"measured_at": "2026-12-11T00:00:00", "sample": {"name": "s", "sha256": sha},
            "config": {"git_commit": commit, "git_dirty": False, "agent_temperature": temperature},
            "aggregate": aggregate([run])}


def test_overlaps_marks_changes_inside_the_before_range_as_noise():
    before = {"mean": 0.9, "min": 0.8, "max": 1.0}
    assert overlaps(before, {"mean": 0.85, "min": 0.85, "max": 0.85})
    assert not overlaps(before, {"mean": 0.5, "min": 0.5, "max": 0.5})
    assert not overlaps(None, before)


def test_compare_reports_config_changes_and_relative_change():
    text = compare_results(_result("abc", "1111111", 0.2, 100.0, 0.9), _result("abc", "2222222", 0.3, 50.0, 0.9))
    assert "agent_temperature: 0.2 -> 0.3" in text
    assert "git_commit" not in text.split("Config changes")[1].split("\n\n")[0]
    wall = next(line for line in text.splitlines() if line.startswith("latency s (wall)"))
    assert "-50% *" in wall
    assert "WARNING" not in text


def test_compare_warns_when_samples_differ():
    assert "WARNING: different samples" in compare_results(_result("a", "1", 0.2, 1.0, 0.9),
                                                           _result("b", "1", 0.2, 1.0, 0.9))
