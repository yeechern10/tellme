import json
from types import SimpleNamespace
import pytest

from tools.jev_experiment import judger_task, judges, tracing
from tools.jev_experiment.backend import HEAD_TOKENS
from tools.jev_experiment.metrics import LEVELS
from tools.jev_experiment.report import compare_to_reference, render, render_reference, summarize


class FakeBackend:
    """Records requests; answers a fixed distribution in jev-style's response shape."""

    name = "fake"

    def __init__(self, probs=None, context_tokens=25_600, fail=False):
        self.context_tokens = context_tokens
        self.head_tokens = HEAD_TOKENS
        self.probs = probs or [0, 0, 0, 0, 0.5, 0.5]
        self.fail = fail
        self.requests = []

    def decide(self, state, questions):
        self.requests.append((state, questions))
        if self.fail:
            raise RuntimeError("model exploded")
        return {"answers": {qid: {"type": "score", "probabilities": {str(i): p for i, p in enumerate(self.probs)}}
                            for qid in questions}, "usage": {"input_tokens": 1234}}


def row(**kw):
    base = {"score_id": "t-event_summary_judger-E_1-1.overall_score", "step": "event_summary",
            "judger_name": "event_summary_judger", "judger_prompt_version": "v3.1.0", "agent_prompt_version": "v1.1.0",
            "agent_model": "deepseek-flash", "trace_id": "t", "observation_id": "o", "gemma_score": 0.9,
            "agent_input": json.dumps({"event": {"event_title": "E"}, "articles": [{"article_ref": "A_1"}]}),
            "agent_output": json.dumps({"summary": "s"})}
    return {**base, **kw}


def test_request_carries_rubric_input_output_and_the_rubrics_own_six_anchors():
    backend = FakeBackend()
    state, questions, cut = judger_task.build_request(row(), backend)
    assert set(state) == {"rubric", "agent_input", "agent_output"}
    assert "## Overall Score" in state["rubric"] and not cut
    q = questions[judger_task.QUESTION_ID]
    assert q["type"] == "score"
    assert [c["label"] for c in q["criteria"]] == [f"{level:.1f}" for level in LEVELS]  # lowest first
    assert q["criteria"][-1]["description"].startswith("no material issues")


def test_long_agent_input_is_cut_in_the_middle_to_fit():
    long_input = "x" * 200_000
    state, _, cut = judger_task.build_request(row(agent_input=long_input), FakeBackend())
    assert cut and len(state["agent_input"]) < len(long_input) and "omitted" in state["agent_input"]


def test_uuid_in_the_state_is_refused():
    with pytest.raises(ValueError, match="UUID"):
        judger_task.build_request(row(agent_input="event 3f2b8c1e-9d4a-4b7e-8c2f-1a2b3c4d5e6f"), FakeBackend())


def test_no_uuid_reaches_the_backend_for_a_normal_row(tmp_path):
    backend = FakeBackend()
    judger_task.run([row()], backend, tmp_path / "p.jsonl", log=lambda *_: None)
    assert not judger_task._UUID_RE.search(json.dumps(backend.requests))


def test_unaudited_version_never_reaches_the_model():
    backend = FakeBackend()
    with pytest.raises(ValueError):
        judger_task.build_request(row(judger_prompt_version="v2.0.0"), backend)
    assert backend.requests == []


def test_run_records_probabilities_without_text_and_resumes(tmp_path):
    out = tmp_path / "p.jsonl"
    rows = [row(), row(score_id="t2", gemma_score=1.0)]
    assert judger_task.run(rows, FakeBackend(), out, log=lambda *_: None) == 2
    assert judger_task.run(rows, FakeBackend(), out, log=lambda *_: None) == 0  # resumed: nothing new
    records = [json.loads(line) for line in out.read_text().splitlines()]
    assert records[0]["probs"] == pytest.approx([0, 0, 0, 0, 0.5, 0.5])
    assert records[0]["expected_score"] == pytest.approx(0.9)
    assert "agent_input" not in records[0] and "agent_output" not in records[0]


def test_model_errors_are_recorded_per_row(tmp_path):
    out = tmp_path / "p.jsonl"
    judger_task.run([row()], FakeBackend(fail=True), out, log=lambda *_: None)
    assert json.loads(out.read_text())["error"] == "RuntimeError"


# --- LLM judges (reference judge, gemma rerun) -----------------------------------------------------------------

def fake_judge_client(*answers):
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    from app.llm.evaluation import llm_judger
    return llm_judger.raw_text_client(FakeListChatModel(responses=list(answers)))


SOL = judges.JudgeSpec(source="openai", model="gpt-6-sol", temperature=0.0, effort="none", max_retries=1)


def test_judge_row_uses_the_rows_rubric_and_records_no_text():
    rec = judges.judge_row(row(), SOL, fake_judge_client("0.7"), context_tokens=100_000)
    assert rec["judge_score"] == 0.7 and rec["attempts"] == 1 and rec["agent_input_cut"] is False
    assert rec["judge"] == "openai-gpt-6-sol-none-t0" and rec["gemma_score"] == 0.9
    assert "agent_input" not in rec and "agent_output" not in rec


def test_judge_row_records_an_unparseable_answer_as_an_error():
    rec = judges.judge_row(row(), SOL, fake_judge_client("great, 7 out of 10"), context_tokens=100_000)
    assert "judge_score" not in rec and rec["error"]


def test_judge_row_refuses_uuids():
    with pytest.raises(ValueError, match="UUID"):
        judges.judge_row(row(agent_output="3f2b8c1e-9d4a-4b7e-8c2f-1a2b3c4d5e6f"), SOL, fake_judge_client("1"),
                         context_tokens=100_000)


def test_openai_temperature_is_sent_only_at_effort_none():
    none = judges.make_client(SOL, "sk-test").first
    low = judges.make_client(judges.JudgeSpec("openai", "gpt-6-sol", None, "low"), "sk-test").first
    assert none.temperature == 0.0 and none.reasoning == {"effort": "none"}
    assert low.temperature is None and low.reasoning == {"effort": "low"}


def test_judge_agent_output_reports_a_cut_input():
    from app.llm.evaluation import llm_judger
    score, attempts, cut = llm_judger.judge_agent_output(
        fake_judge_client("0.5"), "event_summary_judger", "v3.1.0", "x" * 200_000, "{}", 20_000, 1)
    assert (score, attempts, cut) == (0.5, 1, True)


def test_sample_is_seeded_and_spread_over_steps():
    rows = [row(score_id=f"s{i}", step="event_summary") for i in range(50)] + \
           [row(score_id=f"k{i}", step="event_keyword_matching") for i in range(50)] + \
           [row(score_id=f"g{i}", step="article_event_grouping") for i in range(3)]
    a = judges.sample_rows(rows, 20, seed=13)
    assert a == judges.sample_rows(rows, 20, seed=13)
    steps = [r["step"] for r in a]
    assert len(a) == 20 and steps.count("article_event_grouping") == 3
    assert steps.count("event_summary") + steps.count("event_keyword_matching") == 17


# --- Langfuse tracing ------------------------------------------------------------------------------------------------

class FakeLangfuse:
    """The parts of the Langfuse client tracing.py uses; run_experiment runs the task and evaluators in-process."""

    def __init__(self):
        from langfuse.api import NotFoundError
        self._not_found = NotFoundError
        self.datasets: dict[str, dict] = {}
        self.items_created = 0
        self.experiments = []
        self.scores = []
        self.observations = []
        self._trace = None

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

    def get_current_trace_id(self):
        return self._trace

    def run_experiment(self, *, data, task, evaluators, experiment_id, run_name, **kw):
        self.experiments.append({"run_name": run_name, "experiment_id": experiment_id, "n": len(data), **kw})
        for i, item in enumerate(data):
            self._trace = f"exp-trace-{i}"
            output = task(item=item)
            for ev in evaluators:
                for e in ev(input=item.input, output=output, expected_output=item.expected_output):
                    self.scores.append({"trace_id": self._trace, **e})
        return SimpleNamespace(experiment_url="http://langfuse/exp")

    def create_score(self, **kw):
        self.scores.append(kw)

    def start_as_current_observation(self, **kw):
        lf = self

        class Obs:
            def __enter__(self):
                lf.observations.append(kw)
                return self

            def __exit__(self, *a):
                return False

            def update(self, **u):
                lf.observations[-1]["update"] = u
        return Obs()


def test_dataset_sync_adds_each_row_once_with_a_link_to_the_original_trace():
    lf, rows = FakeLangfuse(), [row(), row(score_id="t2")]
    items = tracing.sync_dataset(lf, "d", rows, log=lambda *_: None)
    tracing.sync_dataset(lf, "d", rows, log=lambda *_: None)
    assert lf.items_created == 2 and set(items) == {rows[0]["score_id"], "t2"}
    item = items["t2"]
    assert item.source_trace_id == "t" and item.expected_output == {"gemma_score": 0.9}
    assert item.input["agent_output"] == rows[0]["agent_output"]


def test_run_traced_logs_each_row_as_an_experiment_trace_and_resumes(tmp_path):
    lf, rows, out = FakeLangfuse(), [row(), row(score_id="t2", gemma_score=1.0)], tmp_path / "r.jsonl"
    items = tracing.sync_dataset(lf, "d", rows, log=lambda *_: None)
    kw = dict(dataset="d", rows=rows, items=items, experiment_name="e", run_name="sol | s2", description="",
              metadata={"judge": "sol"}, evaluator=tracing.judge_evaluator, out=out, log=lambda *_: None)
    task = lambda r: {"score_id": r["score_id"], "step": r["step"], "gemma_score": r["gemma_score"],  # noqa: E731
                      "judge_score": 0.8}
    first = tracing.run_traced(lf, task=task, **kw)
    again = tracing.run_traced(lf, task=task, **kw)
    assert first["n"] == 2 and again["n"] == 0 and len(lf.experiments) == 1
    assert first["experiment_id"] == again["experiment_id"] == lf.experiments[0]["experiment_id"]
    records = tracing.read_records(out)
    assert [r["langfuse_trace_id"] for r in records] == ["exp-trace-0", "exp-trace-1"]
    names = {s["name"] for s in lf.scores}
    assert names == {"judge_score", "abs_error_vs_gemma"} and tracing.ORIGINAL_SCORE_NAME not in names
    assert all(s["trace_id"].startswith("exp-trace") for s in lf.scores)  # never the pipeline's traces
    assert json.loads(tracing.sidecar_path(out).read_text())["experiment_url"] == "http://langfuse/exp"


def test_run_scores_have_deterministic_ids_and_never_the_original_name():
    lf = FakeLangfuse()
    n = tracing.post_run_scores(lf, "exp1", {"jev_vs_ref_mae": 0.2, "skipped": None, "overall_score": 1.0}, "c")
    assert n == 1 and lf.scores == [{"dataset_run_id": "exp1", "name": "jev_vs_ref_mae", "value": 0.2,
                                     "data_type": "NUMERIC", "score_id": "exp1-jev_vs_ref_mae", "comment": "c"}]


def test_traced_jev_prediction_reuses_the_cache_and_traces_new_ones(tmp_path):
    lf, cache_path = FakeLangfuse(), tmp_path / "pred.jsonl"
    cache = {"old": {"score_id": "old", "probs": [0, 0, 0, 0, 0, 1], "expected_score": 1.0}}
    cached = judger_task.predict_traced(row(score_id="old"), FakeBackend(), cache, cache_path, lf, "0.8b-v3")
    assert cached["cached"] is True and lf.observations == []
    fresh = judger_task.predict_traced(row(score_id="new"), FakeBackend(), cache, cache_path, lf, "0.8b-v3")
    assert fresh["cached"] is False and fresh["expected_score"] == pytest.approx(0.9)
    assert lf.observations[0]["as_type"] == "generation" and lf.observations[0]["update"]["usage_details"] == {
        "input": 1234}
    assert "new" in cache and json.loads(cache_path.read_text())["score_id"] == "new"


# --- report --------------------------------------------------------------------------------------------------------

def test_report_compares_jev_with_constant_and_gemma_rerun():
    preds = [
        {"score_id": "a", "step": "event_summary", "judger_name": "event_summary_judger",
         "judger_prompt_version": "v3.1.0", "gemma_score": 1.0, "probs": [0, 0, 0, 0, 0, 1], "expected_score": 1.0,
         "latency_s": 2.0},
        {"score_id": "b", "step": "event_summary", "judger_name": "event_summary_judger",
         "judger_prompt_version": "v3.1.0", "gemma_score": 0.8, "probs": [0, 0, 0, 0, 1, 0], "expected_score": 0.8,
         "latency_s": 4.0},
        {"score_id": "c", "step": "event_summary", "judger_name": "event_summary_judger",
         "judger_prompt_version": "v3.1.0", "gemma_score": 0.9, "error": "state_too_long"},
    ]
    reruns = [{"score_id": "a", "judge_score": 0.9}, {"score_id": "b", "error": "ValueError"}]
    s = summarize(preds, reruns)
    g = s["groups"]["event_summary_judger v3.1.0"]
    assert g["jev"]["n"] == 2 and g["jev"]["mae"] == pytest.approx(0.0)
    assert g["constant"]["mae"] == pytest.approx(0.1)
    assert g["gemma_rerun_vs_gemma"]["mae"] == pytest.approx(0.1)  # only the successful rerun
    assert g["jev_vs_gemma_same_rows"]["mae"] == pytest.approx(0.0)
    assert g["latency_s"]["mean"] == 3.0
    assert s["errors"] == {"state_too_long": 1} and s["reruns_failed"] == 1
    text = render(s)
    assert "agreement with gemma" in text and "event_summary_judger v3.1.0" in text


def test_report_against_a_reference_judge():
    base = {"step": "event_summary", "judger_name": "event_summary_judger", "judger_prompt_version": "v3.1.0"}
    preds = [base | {"score_id": "a", "gemma_score": 1.0, "probs": [0, 0, 0, 1, 0, 0], "expected_score": 0.6},
             base | {"score_id": "b", "gemma_score": 0.9, "probs": [0, 0, 0, 0, 0, 1], "expected_score": 1.0}]
    ref = [base | {"score_id": "a", "gemma_score": 1.0, "judge_score": 0.6},
           base | {"score_id": "b", "gemma_score": 0.9, "judge_score": 1.0},
           base | {"score_id": "c", "gemma_score": 0.9, "error": "ValueError"}]
    c = compare_to_reference(preds, ref)
    a = c["groups"]["ALL"]
    assert a["n"] == 2 and a["jev_vs_ref"]["mae"] == pytest.approx(0.0)
    assert a["gemma_vs_ref"]["mae"] == pytest.approx(0.25)
    assert a["constant_vs_ref"]["predicts"] == pytest.approx(0.8)
    assert c["reference_failed"] == 1 and c["jev_missing"] == 0
    assert "agreement with sol" in render_reference(c, "sol")


def test_failed_rows_are_retried_and_the_last_record_counts(tmp_path):
    from tools.jev_experiment.report import read_jsonl

    lf, rows, out = FakeLangfuse(), [row()], tmp_path / "r.jsonl"
    items = tracing.sync_dataset(lf, "d", rows, log=lambda *_: None)
    kw = dict(dataset="d", rows=rows, items=items, experiment_name="e", run_name="sol", description="",
              metadata={}, evaluator=tracing.judge_evaluator, out=out, log=lambda *_: None)
    base = {"score_id": row()["score_id"], "step": "event_summary", "gemma_score": 0.9}
    tracing.run_traced(lf, task=lambda r: base | {"error": "OpenAIAuthenticationError"}, **kw)
    assert tracing.run_traced(lf, task=lambda r: base | {"judge_score": 0.7}, **kw)["n"] == 1
    assert tracing.run_traced(lf, task=lambda r: base | {"judge_score": 0.1}, **kw)["n"] == 0
    assert [r.get("judge_score") for r in read_jsonl(out)] == [0.7]
