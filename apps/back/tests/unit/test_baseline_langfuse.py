"""Baseline runs recorded as Langfuse experiments: dataset sync, run metadata and scores, early failure, opt-out."""

import json
from types import SimpleNamespace

import pytest
from pydantic import SecretStr

from tools import baseline, baseline_langfuse as bl


class FakeLangfuse:
    """The parts of the Langfuse client baseline_langfuse uses; run_experiment runs the task in-process."""

    def __init__(self, auth=True, auth_error=None):
        from langfuse.api import NotFoundError
        self._not_found = NotFoundError
        self.auth, self.auth_error = auth, auth_error
        self.datasets: dict[str, dict] = {}
        self.items_created = 0
        self.experiments = []
        self.scores = []
        self.item_scores = []
        self.flushed = False

    def auth_check(self):
        if self.auth_error:
            raise self.auth_error
        return self.auth

    def get_dataset(self, name):
        if name not in self.datasets:
            raise self._not_found(body="not found")
        return SimpleNamespace(items=list(self.datasets[name].values()))

    def create_dataset(self, *, name, **kw):
        self.datasets[name] = {}

    def create_dataset_item(self, *, dataset_name, id, **kw):
        self.items_created += 1
        self.datasets[dataset_name][id] = SimpleNamespace(id=id, **kw)

    @staticmethod
    def create_trace_id(*, seed=None):
        import hashlib
        return hashlib.sha256(seed.encode()).hexdigest()[:32]

    def run_experiment(self, *, name, data, task, evaluators, experiment_id, run_name, metadata, **kw):
        self.experiments.append({"name": name, "run_name": run_name, "experiment_id": experiment_id,
                                 "n": len(data), "metadata": metadata})
        for item in data:
            output = task(item=item)
            for ev in evaluators:
                self.item_scores += ev(input=item.input, output=output)
        return SimpleNamespace(experiment_url="http://langfuse/exp")

    def create_score(self, **kw):
        self.scores.append(kw)

    def flush(self):
        self.flushed = True


def make_sample():
    return {"name": "s1", "recorded_at": "2026-12-14T00:00:00", "query_list": ["q"], "time_range": "pd",
            "language": "en", "results": [
                {"title": "A", "link": "http://a", "snippet": "x", "published_at": None, "source": "src",
                 "article_language": "en", "article_type": "news", "content": "text", "fetch_error": None},
                {"title": "B", "link": "http://b", "snippet": "y", "published_at": None, "source": "src",
                 "article_language": "en", "article_type": "news", "content": None, "fetch_error": "boom"}]}


def settings(**kw):
    base = dict(LANGFUSE_PUBLIC_KEY="pk", LANGFUSE_SECRET_KEY="sk", LANGFUSE_TRACING_ENABLED=True,
                LANGFUSE_BASE_URL="http://lf", EVENT_CONCURRENCY=4, AGENT_TEMPERATURE=0.2, EMBEDDING_MODEL="m")
    return SimpleNamespace(**(base | kw))


def make_runs():
    ok = baseline.RunMetrics(wall_seconds=10.0, events=2, articles=2)
    ok.attempts["event_summary"] += [1, 3]
    ok.input_tokens["event_summary"] = 1000
    ok.judger_scores["event_summary_judger"] += [0.5, 0.7]
    bad = baseline.RunMetrics(ok=False, error="boom", wall_seconds=20.0)
    return [ok, bad]


def make_result(runs):
    return {"sample": {"name": "s1", "sha256": "abc", "articles": 2},
            "config": {"git_commit": "1234567890abcdef", "git_dirty": False,
                       "steps": {"event_summary": {"agent": {"source": "deepseek", "model": "flash",
                                                             "prompt_version": "latest"}}}},
            "aggregate": baseline.aggregate(runs), "runs": [vars(r) for r in runs]}


OUTCOME = {"http://a": {"in_events": 1, "discarded": False}, "http://b": {"in_events": 0, "discarded": True}}


def test_dataset_sync_is_idempotent_and_keeps_article_text_local():
    lf, sample = FakeLangfuse(), make_sample()
    first = bl.sync_dataset(lf, "s1", sample, log=lambda *_: None)
    assert lf.items_created == 2 and set(first) == {"http://a", "http://b"}
    again = bl.sync_dataset(lf, "s1", sample, log=lambda *_: None)
    assert lf.items_created == 2  # nothing new
    assert {k: v.id for k, v in again.items()} == {k: v.id for k, v in first.items()}
    sample["results"].append({**sample["results"][0], "link": "http://c", "title": "C"})
    bl.sync_dataset(lf, "s1", sample, log=lambda *_: None)
    assert lf.items_created == 3  # only the new article
    payload = json.dumps([vars(i) for i in lf.datasets["baseline/s1"].values()])
    assert "text" not in json.loads(payload)[0]["input"] and '"content"' not in payload


def test_record_baseline_sends_a_run_per_run_plus_mean_with_metadata_and_scores():
    lf, runs = FakeLangfuse(), make_runs()
    result = make_result(runs)
    recorded = bl.record_baseline(lf, sample_name="s1", sample=make_sample(), result=result, runs=runs,
                                  outcomes=[OUTCOME, OUTCOME], settings=settings(), result_file="r/20261214-s1.json",
                                  stamp="20261214T000000Z", log=lambda *_: None)
    names = [e["run_name"] for e in lf.experiments]
    assert names == ["s1/20261214T000000Z/1234567/run-1", "s1/20261214T000000Z/1234567/run-2",
                     "s1/20261214T000000Z/1234567/mean"]
    assert len(recorded) == 3 and lf.flushed
    assert all(e["name"] == "baseline/s1" and e["n"] == 2 for e in lf.experiments)
    meta = lf.experiments[0]["metadata"]
    assert meta["sample"] == "s1" and meta["git_short_sha"] == "1234567" and meta["result_file"] == "r/20261214-s1.json"
    assert meta["event_summary.agent"] == "deepseek/flash@latest" and meta["EVENT_CONCURRENCY"] == "4"
    assert all(isinstance(v, str) for v in meta.values())
    by_run = {}
    for s in lf.scores:
        by_run.setdefault(s["dataset_run_id"], {})[s["name"]] = s["value"]
    exp = {e["run_name"].rsplit("/", 1)[1]: e["experiment_id"] for e in lf.experiments}
    assert by_run[exp["run-1"]]["latency_wall_seconds"] == 10.0
    assert by_run[exp["run-1"]]["judger.event_summary_judger"] == pytest.approx(0.6)
    assert by_run[exp["run-1"]]["event_summary.input_tokens"] == 1000.0
    assert by_run[exp["run-2"]]["failure_rate"] == 1.0
    assert by_run[exp["mean"]]["latency_wall_seconds"] == 15.0 and by_run[exp["mean"]]["failure_rate"] == 0.5
    assert len({s["score_id"] for s in lf.scores}) == len(lf.scores)  # deterministic, distinct ids
    assert [s["value"] for s in lf.item_scores[:2]] == [1.0, 0.0]  # article_in_event per article


def test_recording_twice_reuses_dataset_and_ids():
    lf, runs = FakeLangfuse(), make_runs()
    kw = dict(sample_name="s1", sample=make_sample(), result=make_result(runs), runs=runs, outcomes=[OUTCOME] * 2,
              settings=settings(), result_file="f", stamp="20261214T000000Z", log=lambda *_: None)
    bl.record_baseline(lf, **kw)
    ids = [s["score_id"] for s in lf.scores]
    bl.record_baseline(lf, **kw)
    assert lf.items_created == 2 and [s["score_id"] for s in lf.scores[len(ids):]] == ids


def test_metadata_has_no_secrets():
    runs = make_runs()
    meta = bl.run_metadata(make_result(runs), settings(DEEPSEEK_API_KEY="leak", LANGFUSE_SECRET_KEY="sk-leak"),
                           "f", "n")
    assert "leak" not in json.dumps(meta) and "sk-leak" not in json.dumps(meta)


@pytest.mark.parametrize("kw, text", [
    ({"LANGFUSE_PUBLIC_KEY": None}, "keys are missing"),
    ({"LANGFUSE_SECRET_KEY": None}, "keys are missing"),
    ({"LANGFUSE_PUBLIC_KEY": SecretStr("")}, "keys are missing"),
    ({"LANGFUSE_SECRET_KEY": SecretStr("")}, "keys are missing"),
    ({"LANGFUSE_SECRET_KEY": ""}, "keys are missing"),
    ({"LANGFUSE_TRACING_ENABLED": False}, "TRACING_ENABLED"),
])
def test_preflight_fails_without_keys_or_tracing(kw, text):
    made = []
    with pytest.raises(SystemExit, match=text) as err:
        bl.preflight(settings(**kw), lambda: made.append(1))
    assert "--no-langfuse" in str(err.value) and not made


def test_preflight_fails_when_unreachable_or_rejected():
    with pytest.raises(SystemExit, match="not reachable"):
        bl.preflight(settings(), lambda: FakeLangfuse(auth_error=ConnectionError("down")))
    with pytest.raises(SystemExit, match="rejected the keys"):
        bl.preflight(settings(), lambda: FakeLangfuse(auth=False))
    lf = FakeLangfuse()
    assert bl.preflight(settings(), lambda: lf) is lf


def _args(monkeypatch, tmp_path, *argv):
    """Run baseline.main() with run_baseline replaced; returns the call."""
    calls = []
    monkeypatch.setattr(baseline, "run_baseline", lambda *a, **k: calls.append((a, k)))
    monkeypatch.setattr("sys.argv", ["baseline", "run", "--sample", "s1", "--runs", "2", *argv])
    baseline.main()
    return calls


def test_cli_records_by_default_and_no_langfuse_skips_it(monkeypatch, tmp_path):
    assert _args(monkeypatch, tmp_path) == [(("s1", 2), {"use_langfuse": True})]
    assert _args(monkeypatch, tmp_path, "--no-langfuse") == [(("s1", 2), {"use_langfuse": False})]


def _sample_file(tmp_path, monkeypatch):
    monkeypatch.setattr(baseline, "SAMPLES_DIR", tmp_path / "samples")
    path = baseline.sample_path("s1")
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(make_sample()), encoding="utf-8")


def test_run_baseline_fails_before_the_replay_when_langfuse_is_missing(monkeypatch, tmp_path):
    from app.core import config
    _sample_file(tmp_path, monkeypatch)
    monkeypatch.setattr(config.settings, "LANGFUSE_PUBLIC_KEY", None)
    monkeypatch.setattr(config.settings, "LANGFUSE_SECRET_KEY", None)
    monkeypatch.setattr(baseline, "run_once", lambda *a, **k: pytest.fail("the replay must not start"))
    with pytest.raises(SystemExit, match="Langfuse keys are missing"):
        baseline.run_baseline("s1", 1)


def _stub_replay(monkeypatch, tmp_path):
    """Replace everything run_baseline needs from the outside world; returns the lists the stubs record."""
    import langchain_huggingface
    import langfuse
    import psycopg

    from app.core import config
    from app.llm import tokenizer
    from app.packages import observability

    _sample_file(tmp_path, monkeypatch)
    monkeypatch.setattr(baseline, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(langchain_huggingface, "HuggingFaceEmbeddings", lambda **kw: object())
    monkeypatch.setattr(tokenizer, "TokenizerWrapper", lambda *a, **kw: object())
    monkeypatch.setattr(langfuse, "get_client", lambda: SimpleNamespace(flush=lambda: None))
    monkeypatch.setattr(psycopg, "connect", lambda *a, **kw: pytest.fail("no outcome query expected"))
    monkeypatch.setattr(baseline, "prepare_baseline_db", lambda *a, **kw: None)
    monkeypatch.setattr(baseline, "run_once", lambda *a, **kw: make_runs()[0])
    monkeypatch.setattr(config.settings, "POSTGRES_DB", config.settings.POSTGRES_DB)  # restored on teardown
    calls = {"init": 0}
    monkeypatch.setattr(observability, "init_langfuse", lambda *a, **kw: calls.__setitem__("init", calls["init"] + 1))
    return calls


def test_a_failed_recording_keeps_the_local_json_and_names_its_path(monkeypatch, tmp_path):
    _stub_replay(monkeypatch, tmp_path)
    monkeypatch.setattr(bl, "preflight", lambda settings, make: FakeLangfuse())

    class Conn:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False
    import psycopg
    monkeypatch.setattr(psycopg, "connect", lambda *a, **kw: Conn())
    monkeypatch.setattr(bl, "article_outcomes", lambda conn, links: OUTCOME)

    def boom(*a, **kw):
        raise RuntimeError("langfuse went away")
    monkeypatch.setattr(bl, "record_baseline", boom)

    with pytest.raises(SystemExit) as err:
        baseline.run_baseline("s1", 1)
    files = list((tmp_path / "results").glob("*-s1.json"))
    assert len(files) == 1 and json.loads(files[0].read_text())["sample"]["name"] == "s1"
    assert str(files[0]) in str(err.value) and "langfuse went away" in str(err.value)


def test_no_langfuse_skips_preflight_and_recording(monkeypatch, tmp_path):
    calls = _stub_replay(monkeypatch, tmp_path)
    monkeypatch.setattr(bl, "preflight", lambda *a, **kw: pytest.fail("preflight must be skipped"))
    monkeypatch.setattr(bl, "record_baseline", lambda *a, **kw: pytest.fail("recording must be skipped"))
    out = baseline.run_baseline("s1", 1, use_langfuse=False)
    assert out.is_file() and calls["init"] == 1  # the pipeline's own tracing client is still initialised
