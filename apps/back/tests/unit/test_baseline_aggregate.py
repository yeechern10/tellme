from tools.baseline import RunMetrics, aggregate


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
