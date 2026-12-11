import pytest

from app.llm.evaluation.llm_judger import parse_single_score


@pytest.mark.parametrize(
    ("text", "expected"),
    [("0.75", 0.75), ("Score: 1", 1.0), ("0", 0.0), (" .5\n", 0.5), ("1e-1", 0.1)],
)
def test_parses_one_score_in_range(text, expected):
    assert parse_single_score(text) == pytest.approx(expected)


@pytest.mark.parametrize("text", ["", "no score", "0.5 or 0.6", "1.5", "-0.1", "0..5", "nan"])
def test_rejects_invalid_output(text):
    with pytest.raises(ValueError):
        parse_single_score(text)


def test_rejects_non_text():
    with pytest.raises(ValueError):
        parse_single_score(0.5)


@pytest.mark.target
def test_judger_score_id_is_unique_per_agent_call(monkeypatch):
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    from app.llm.evaluation import llm_judger
    from tests.pipeline.fakes import FakeLangfuse

    langfuse = FakeLangfuse()
    monkeypatch.setattr(llm_judger, "get_client", langfuse)
    model = FakeListChatModel(responses=["0.8", "0.6"])
    monkeypatch.setattr(llm_judger, "get_llm_client", lambda **_: model)
    common = dict(agent_input="in", agent_output="out", agent_model_name="m", agent_model_source="deepseek",
                  agent_prompt_version="v1.0.0", agent_temperature=0.2, trace_id="t", observation_id="o",
                  judger_name="event_resolution_judger", judger_model_name="j", judger_model_source="ollama",
                  judger_prompt_version="latest", judger_temperature=0.0, max_retries=1, api_key="")

    llm_judger.score_agent_output(**common, score_ref="G_1")
    llm_judger.score_agent_output(**common, score_ref="G_2")

    assert [s["score_id"] for s in langfuse.scores] == ["t-event_resolution_judger-G_1.overall_score",
                                                        "t-event_resolution_judger-G_2.overall_score"]
    assert [s["value"] for s in langfuse.scores] == [0.8, 0.6]
    assert langfuse.scores[0]["metadata"]["judger_name"] == "event_resolution_judger"
