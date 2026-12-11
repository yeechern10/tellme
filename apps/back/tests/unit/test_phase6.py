"""Phase 6: judger input fits its context, grouping splits large inputs."""

from dataclasses import replace

from app.core.config import Settings
from app.llm import grouping
from app.llm.agent_runner import PipelineSteps
from app.llm.evaluation.llm_judger import fit_agent_input
from app.llm.outputs import EventGroupingAgentResult


def test_judger_input_keeps_output_and_both_ends_of_the_input():
    agent_input = "START " + "x" * 30_000 + " END"
    fitted = fit_agent_input(agent_input, "the output", "prompt", context_tokens=4096)
    assert fitted.startswith("START ") and fitted.endswith(" END") and "characters of the agent input omitted" in fitted
    assert len(fitted) // 3 < 4096
    assert fit_agent_input("short", "the output", "prompt", context_tokens=4096) == "short"
    assert fit_agent_input("short", "y" * 30_000, "prompt", context_tokens=4096) is None


def steps(**overrides):
    return PipelineSteps.from_settings(Settings(_env_file=None, DEEPSEEK_API_KEY="k", BRAVE_SEARCH_API_KEY="k",
                                                **overrides))


def articles(n):
    return [{"article_ref": f"A_{i}", "title": f"Headline number {i} " + "word " * 10, "source_name": "S",
             "published_at": None} for i in range(1, n + 1)]


def test_grouping_fits_one_call_when_it_can():
    step = steps().grouping  # deepseek: 1M-token window
    assert [len(b) for b in grouping.grouping_batches(articles(44), step)] == [44]
    assert [len(b) for b in grouping.grouping_batches(articles(250), step)] == [100, 100, 50]


def test_grouping_batches_fit_a_small_context_and_prefix_group_refs(monkeypatch):
    step = steps(ARTICLE_EVENT_GROUPING_AGENT_SOURCE="ollama", ARTICLE_EVENT_GROUPING_AGENT_MODEL="gemma4:e4b",
                 OLLAMA_NUM_CTX=4096).grouping
    step = replace(step, agent=replace(step.agent, num_ctx=4096))
    batches = grouping.grouping_batches(articles(80), step)
    assert len(batches) > 1 and sum(map(len, batches)) == 80

    calls = []

    def fake_run_agent(step, user_content, score_ref="", **_):
        calls.append(score_ref)
        return EventGroupingAgentResult(event_groups=[{"group_ref": "G_1", "event_candidate_title": "t",
                                                       "article_refs": ["A_1"], "grouping_evidence": "e",
                                                       "confidence": 0.9}])

    monkeypatch.setattr(grouping, "run_agent", fake_run_agent)
    monkeypatch.setattr(grouping, "grouping_batches", lambda *a, **k: [articles(2), articles(2)])
    result = grouping.group_articles_by_event.__wrapped__(set(), {}, None, step)
    assert calls == ["B1", "B2"]
    assert [g["group_ref"] for g in result["event_groups"]] == ["B1_G_1", "B2_G_1"]
