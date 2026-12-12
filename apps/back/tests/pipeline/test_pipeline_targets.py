"""Phase 1 target behaviour of the whole pipeline (written failing before the fixes)."""

import json
from dataclasses import replace

import pytest

from app.llm.outputs import (
    EventGroupingAgentResult,
    EventKeywordMatchingAgentResult,
    EventResolutionAgentResult,
    EventSummaryAgentResult,
)
from app.packages.collect_news import collect_article_pipeline
from tests.pipeline.fakes import FakeEmbeddings, SearchResult, at
from tests.pipeline.test_pipeline_characterization import ELECTION, FLOOD_1, FLOOD_2, FLOOD_3, OPINION, by_title, run

pytestmark = [pytest.mark.db, pytest.mark.target]

NO_TEXT = SearchResult("Election recount ordered", "https://news.test/recount", "", at(10, 10))


def summary_inputs(llm) -> list[dict]:
    return [json.loads(c.user_text) for c in llm.calls_for(EventSummaryAgentResult)]


def test_summary_receives_the_json_its_prompt_documents(app_db, keywords, settings, fakes):
    web, llm = fakes
    run(settings, web, [FLOOD_1, FLOOD_2, ELECTION])

    inputs = summary_inputs(llm)
    assert len(inputs) == 2
    for payload in inputs:
        assert set(payload) == {"event", "articles"}
        assert set(payload["event"]) == {"event_title", "current_summary", "current_confidence_score",
                                         "current_importance_score", "current_locations",
                                         "current_companies"}  # prompt v1.1.0
        assert payload["event"]["current_summary"] is None
        assert payload["event"]["current_locations"] == payload["event"]["current_companies"] == []
        for article in payload["articles"]:
            assert set(article) == {"article_title", "article_source", "article_published_at", "article_content",
                                    "content_truncated"}
            assert article["content_truncated"] is False
    flood = next(p for p in inputs if "Flood" in p["event"]["event_title"])
    assert [a["article_content"] for a in flood["articles"]] == [FLOOD_1.content, FLOOD_2.content]


def test_existing_summary_is_sent_as_current_summary(app_db, keywords, settings, fakes):
    web, llm = fakes
    first = by_title(run(settings, web, [FLOOD_1, FLOOD_2]))
    llm.calls.clear()

    run(settings, web, [FLOOD_3])

    (payload,) = summary_inputs(llm)
    assert payload["event"]["current_summary"] == first["Flood event"].summary
    assert payload["event"]["current_importance_score"] == pytest.approx(0.6)


def test_summary_is_carried_across_batches(app_db, keywords, settings, fakes, monkeypatch):
    from app.llm import summary

    real = summary.get_contents
    monkeypatch.setattr(summary, "get_contents",
                        lambda **kw: [[item] for batch in real(**kw) for item in batch])  # one article per call
    web, llm = fakes
    llm.overrides[EventSummaryAgentResult] = lambda a: {**a, "summary": f"summary #{len(llm.calls)}"}

    events = by_title(run(settings, web, [FLOOD_1, FLOOD_2]))

    first, second = summary_inputs(llm)
    assert first["event"]["current_summary"] is None
    assert second["event"]["current_summary"] == "summary #3"  # the first batch's answer (calls: group, resolve)
    assert events["Flood event"].summary == "summary #4"


def test_event_without_any_article_text_is_not_created(app_db, keywords, settings, fakes):
    web, llm = fakes
    events = run(settings, web, [NO_TEXT])

    assert events == []
    assert llm.calls_for(EventSummaryAgentResult) == []
    assert llm.calls_for(EventKeywordMatchingAgentResult) == []
    with app_db.connect() as conn:
        assert conn.execute("SELECT count(*) FROM events").fetchone()[0] == 0
        status, error = conn.execute("SELECT content_status, content_error FROM articles").fetchone()
        assert status == "failed" and error


def test_discarded_articles_are_persisted(app_db, keywords, settings, fakes):
    web, _ = fakes
    run(settings, web, [FLOOD_1, OPINION])
    with app_db.connect() as conn:
        rows = dict(conn.execute("SELECT link, (discarded, discarded_reason) FROM articles").fetchall())
    assert rows[OPINION.link] == ("t", "opinion")
    assert rows[FLOOD_1.link] == ("f", None)


def test_completed_articles_are_not_refetched_and_keep_their_stored_content(app_db, settings, fakes):
    web, _ = fakes
    web.results = [FLOOD_1]
    collect_article_pipeline("brave", "k", ["q"], embedding_model=FakeEmbeddings())
    web.fetched.clear()

    # Relative dates ("2 hours ago") make the same article look newer on every search.
    web.results = [replace(FLOOD_1, published_at=at(10, 20))]
    (article,) = collect_article_pipeline("brave", "k", ["q"], embedding_model=FakeEmbeddings()).values()

    assert web.fetched == []
    assert article.content == FLOOD_1.content and article.content_status == "completed"
    assert article.embedded


def test_invented_refs_are_skipped(app_db, keywords, settings, fakes):
    web, llm = fakes

    def grouping(a):
        a["event_groups"][0]["article_refs"].append("A_99")
        a["uncertain_articles"] = [{"article_ref": "A_98", "reason": "invented"}]
        return a

    def resolution(a):
        for new in a.get("create_new", []):
            new["article_refs"].append("A_97")
        a["match_candidate"] = a.get("match_candidate", []) + [{
            "event_ref": "E_99", "decision": "match_same_batch", "article_refs": ["A_96"], "confidence": 0.5,
            "evidence": "invented"}]
        a["uncertain_articles"] = [{"article_ref": "A_95", "reason": "invented"}]
        return a

    def keywords_(a):
        a["keyword_matches"].append({"keyword_ref": "K_99", "relevance_score": 0.5, "reason": "invented"})
        return a

    llm.overrides = {EventGroupingAgentResult: grouping, EventResolutionAgentResult: resolution,
                     EventKeywordMatchingAgentResult: keywords_}

    events = by_title(run(settings, web, [FLOOD_1, FLOOD_2, ELECTION]))

    assert set(events) == {"Flood event", "Election event"}
    assert len(events["Flood event"].article_ids) == 2


def test_attempt_scores_have_one_id_per_agent_call(app_db, keywords, settings, fakes, langfuse):
    from fastapi import BackgroundTasks

    web, _ = fakes
    tasks = BackgroundTasks()
    run(settings, web, [FLOOD_1, FLOOD_2, ELECTION], tasks)

    judged = [(t.kwargs["judger_name"], t.kwargs["score_ref"]) for t in tasks.tasks]
    assert len(set(judged)) == len(judged) == 7  # judger score ids are unique per call too

    ids = [s["score_id"] for s in langfuse.scores if s["name"] == "total_attempts"]
    assert len(ids) == 7  # 1 grouping + 2 resolution + 2 summary + 2 keyword calls
    assert len(set(ids)) == len(ids)
