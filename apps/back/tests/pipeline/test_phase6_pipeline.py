"""Phase 6 target behaviour across the pipeline."""

import json

import pytest
from fastapi import BackgroundTasks

from app.llm import summary
from tests.pipeline.test_pipeline_characterization import FLOOD_1, FLOOD_2, run

pytestmark = [pytest.mark.db, pytest.mark.target]


def test_a_summary_over_several_batches_is_judged_once(app_db, keywords, settings, fakes, monkeypatch):
    real = summary.get_contents
    monkeypatch.setattr(summary, "get_contents",
                        lambda **kw: [[item] for batch in real(**kw) for item in batch])  # one article per call
    web, _ = fakes
    tasks = BackgroundTasks()
    run(settings, web, [FLOOD_1, FLOOD_2], background_tasks=tasks)
    judgers = [t.kwargs["judger_name"] for t in tasks.tasks]
    assert judgers.count("event_summary_judger") == 1  # two summary calls, one judgement of the final summary


from app.llm.outputs import EventGroupingAgentResult, UncertainResolutionAgentResult  # noqa: E402
from tests.pipeline.fakes import SearchResult, at  # noqa: E402
from tests.pipeline.test_pipeline_characterization import (  # noqa: E402
    ELECTION,
    assert_no_db_uuids_sent,
    by_title,
    db_ids,
)

# A headline that names no topic; the article text does.
VAGUE = SearchResult("Residents describe a long night", "https://news.test/vague",
                     "Residents of Riverside describe the flood that reached their homes.", at(10, 11))
VAGUE_OPINION = SearchResult("Opinion: a long night, again", "https://news.test/vague-opinion",
                             "Columnists reflect on yet another night.", at(10, 12))


def make_uncertain(llm, *titles):
    """Grouping marks the articles with these titles uncertain instead of grouping them."""
    def grouping(answer):
        refs = {c["article_ref"] for c in json.loads(llm.calls[-1].user_text) if c["title"] in titles}
        for group in answer["event_groups"]:
            group["article_refs"] = [r for r in group["article_refs"] if r not in refs]
        answer["event_groups"] = [g for g in answer["event_groups"] if g["article_refs"]]
        answer["non_event_articles"] = [a for a in answer.get("non_event_articles", []) if a["article_ref"] not in refs]
        answer["uncertain_articles"] = [{"article_ref": r, "reason": "vague title"} for r in sorted(refs)]
        return answer
    llm.overrides[EventGroupingAgentResult] = grouping


def test_uncertain_articles_are_resolved_from_their_text(app_db, keywords, settings, fakes):
    web, llm = fakes
    make_uncertain(llm, VAGUE.title, VAGUE_OPINION.title)
    events = by_title(run(settings, web, [FLOOD_1, FLOOD_2, ELECTION, VAGUE, VAGUE_OPINION]))

    calls = llm.calls_for(UncertainResolutionAgentResult)
    assert len(calls) == 1
    sent = json.loads(calls[0].user_text)
    assert {a["title"] for a in sent["articles"]} == {VAGUE.title, VAGUE_OPINION.title}
    assert {e["event_title"] for e in sent["candidate_events"]} == {"Flood event", "Election event"}
    assert "https://news.test/vague" in {a.link for a in events["Flood event"].articles.values()}
    with app_db.connect() as conn:
        assert conn.execute("SELECT discarded, discarded_reason FROM articles WHERE link = %s",
                            (VAGUE_OPINION.link,)).fetchone() == (True, "opinion")
    assert_no_db_uuids_sent(llm, db_ids(app_db))  # hard constraint, including the new step's messages


def test_uncertain_resolution_can_be_turned_off(app_db, keywords, settings, fakes):
    web, llm = fakes
    settings.UNCERTAIN_RESOLUTION_ENABLED = False
    make_uncertain(llm, VAGUE.title)
    events = by_title(run(settings, web, [FLOOD_1, FLOOD_2, VAGUE]))
    assert llm.calls_for(UncertainResolutionAgentResult) == []
    assert "https://news.test/vague" not in {a.link for a in events["Flood event"].articles.values()}


VAGUE_2 = SearchResult("A town counts the cost", "https://news.test/vague-2",
                       "Riverside counts the cost after the flood receded.", at(10, 13))


def test_later_uncertain_calls_can_join_events_earlier_calls_created(app_db, keywords, settings, fakes, monkeypatch):
    from app.core import pipeline

    monkeypatch.setattr(pipeline, "ARTICLES_PER_CALL", 1)  # one article per call
    web, llm = fakes
    make_uncertain(llm, VAGUE.title, VAGUE_2.title)
    events = run(settings, web, [VAGUE, VAGUE_2])

    first, second = [json.loads(c.user_text) for c in llm.calls_for(UncertainResolutionAgentResult)]
    assert first["candidate_events"] == []
    assert [e["event_ref"] for e in second["candidate_events"]] == ["new_event_1"]
    assert len(events) == 1 and len(events[0].article_ids) == 2  # one flood event, not two
