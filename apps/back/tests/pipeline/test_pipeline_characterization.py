"""Characterization of article_event_pipeline against a real pgvector DB, with every external seam faked.

Guards behaviour that the Phase 2-4 refactors must preserve. Known bugs (re-fetching, `discarded` never
persisted, summary input format, ...) are deliberately not asserted here; their corrected behaviour lives
in target tests.
"""

import pytest
from fastapi import BackgroundTasks

from app.core.config import Settings
from app.core.pipeline import article_event_pipeline
from app.llm.outputs import (
    EventGroupingAgentResult,
    EventKeywordMatchingAgentResult,
    EventResolutionAgentResult,
    EventSummaryAgentResult,
)
from tests.pipeline.fakes import UUID_RE, FakeEmbeddings, FakeLLM, FakeTokenizer, FakeWeb, SearchResult, at, topic_vector

pytestmark = [pytest.mark.db, pytest.mark.characterization]

FLOOD_1 = SearchResult("Flood hits Riverside town", "https://news.test/flood-1", "Flood waters rose overnight in Riverside.", at(10, 6))
FLOOD_2 = SearchResult("Riverside flood: residents evacuated", "https://news.test/flood-2", "Hundreds evacuated as the flood spread.", at(10, 9))
ELECTION = SearchResult("Election results announced in Northland", "https://news.test/election", "The election commission announced results.", at(10, 7))
OPINION = SearchResult("Opinion: why opinion pages matter", "https://news.test/opinion", "An opinion piece about opinion pages.", at(10, 5))
FLOOD_3 = SearchResult("Flood damage estimated in Riverside", "https://news.test/flood-3", "Officials estimated the flood damage.", at(11, 8))


@pytest.fixture
def settings() -> Settings:
    return Settings(
        _env_file=None,
        BRAVE_SEARCH_API_KEY="test", DEEPSEEK_API_KEY="test",
        AGENT_SOURCE="deepseek", AGENT_MODEL="deepseek-flash",
        JUDGER_SOURCE="ollama", JUDGER_MODEL="gemma4:e4b",
        AGENT_MAX_RETRIES=2, JUDGER_MAX_RETRIES=2,
    )


@pytest.fixture
def keywords(app_db) -> dict[str, str]:
    """A tiny IPTC-like tree: Disaster > Floods, plus Elections. Returns label -> id."""
    with app_db.connect(autocommit=True) as conn:
        def add(label, parent=None, vec_text=""):
            row = conn.execute(
                # init-keywords always writes a synonyms array (a NULL one breaks Keyword(**row): Phase 1 fix).
                "INSERT INTO keywords (source_id, label, definition, parent_id, synonyms, keyword_type, embedding) "
                "VALUES (%s, %s, %s, %s, %s, 'iptc_media_topic', %s::vector) RETURNING id",
                (f"src-{label}", label, f"{label} definition", parent, [], str(topic_vector(vec_text))),
            ).fetchone()
            return row[0]

        disaster = add("Disaster")
        return {
            "Disaster": str(disaster),
            "Floods": str(add("Floods", disaster, "flood")),
            "Elections": str(add("Elections", None, "election")),
        }


@pytest.fixture
def fakes(monkeypatch):
    web, llm = FakeWeb(), FakeLLM()
    monkeypatch.setattr("app.packages.collect_news.brave_search_articles", web.search)
    monkeypatch.setattr("app.packages.collect_news.fetch_article_content", web.fetch)
    monkeypatch.setattr("app.llm.detect_event.get_llm_client", llm.client)
    monkeypatch.setattr("app.llm.match_keyword.get_llm_client", llm.client)
    return web, llm


def run(settings, web, results, background_tasks=None):
    web.results = results
    return article_event_pipeline(
        settings=settings,
        query_list=["riverside"],
        time_range="pd",
        language="en",
        background_tasks=background_tasks,
        tokenizer=FakeTokenizer(),
        embedding_model=FakeEmbeddings(),
    )


def db_ids(db) -> set[str]:
    with db.connect() as conn:
        rows = conn.execute(
            "SELECT id::text FROM articles UNION ALL SELECT id::text FROM events UNION ALL SELECT id::text FROM keywords"
        ).fetchall()
    return {r[0] for r in rows}


def assert_no_db_uuids_sent(llm: FakeLLM, ids: set[str]):
    """Hard constraint: LLMs only ever see short refs, never database UUIDs."""
    for call in llm.calls:
        text = call.text
        for id_ in ids:
            assert id_ not in text and id_.replace("-", "_") not in text, f"{call.schema.__name__} saw DB id {id_}"
        # Fixture content contains no UUID-shaped text, so any match here came from the pipeline.
        assert not UUID_RE.search(call.user_text), f"{call.schema.__name__} input contains a UUID"


def by_title(events):
    return {e.title: e for e in events}


def test_first_run_creates_events_and_persists_them(app_db, keywords, settings, fakes):
    web, llm = fakes
    tasks = BackgroundTasks()

    events = run(settings, web, [FLOOD_1, FLOOD_2, ELECTION, OPINION], tasks)

    # One event per real-world topic; the opinion piece is not part of any event.
    assert set(by_title(events)) == {"Flood event", "Election event"}
    flood, election = by_title(events)["Flood event"], by_title(events)["Election event"]
    assert len(flood.article_ids) == 2 and len(election.article_ids) == 1
    for e in events:
        assert e.id is not None
        assert e.summary and e.importance_score is not None and e.published_at_range is not None
    assert flood.published_at_range == (FLOOD_1.published_at, FLOOD_2.published_at)
    assert {k.label for k, _ in flood.keywords.values()} == {"Floods"}
    assert {k.label for k, _ in election.keywords.values()} == {"Elections"}

    # One grouping call; then one resolution, summary and keyword call per event.
    assert len(llm.calls_for(EventGroupingAgentResult)) == 1
    assert len(llm.calls_for(EventResolutionAgentResult)) == 2
    assert len(llm.calls_for(EventSummaryAgentResult)) == 2
    assert len(llm.calls_for(EventKeywordMatchingAgentResult)) == 2
    grouping_input = llm.calls_for(EventGroupingAgentResult)[0].user_text
    assert all(f'"A_{i}"' in grouping_input for i in range(1, 5))

    with app_db.connect() as conn:
        articles = conn.execute("SELECT link, content_status, embedding IS NOT NULL FROM articles").fetchall()
        assert {(link, status, has_emb) for link, status, has_emb in articles} == {
            (r.link, "completed", True) for r in (FLOOD_1, FLOOD_2, ELECTION, OPINION)
        }
        assert conn.execute("SELECT count(*) FROM events").fetchone()[0] == 2
        assert conn.execute("SELECT count(*) FROM event_article_relationships").fetchone()[0] == 3
        linked = conn.execute(
            "SELECT k.label FROM event_keyword_relationships r JOIN keywords k ON k.id = r.keyword_id"
        ).fetchall()
        assert sorted(r[0] for r in linked) == ["Elections", "Floods"]
        opinion_events = conn.execute(
            "SELECT count(*) FROM event_article_relationships r JOIN articles a ON a.id = r.article_id WHERE a.link = %s",
            (OPINION.link,),
        ).fetchone()[0]
        assert opinion_events == 0

    assert_no_db_uuids_sent(llm, db_ids(app_db))

    # Hard constraint: judgers are only queued; the pipeline returns before any of them runs.
    judger_names = sorted(t.kwargs["judger_name"] for t in tasks.tasks)
    assert judger_names == sorted(
        ["article_event_grouping_judger"] + ["event_resolution_judger"] * 2
        + ["event_summary_judger"] * 2 + ["event_keyword_matching_judger"] * 2
    )
    ids = db_ids(app_db)
    for t in tasks.tasks:
        for id_ in ids:
            assert id_ not in t.kwargs["agent_input"] and id_ not in t.kwargs["agent_output"]


def test_second_run_attaches_new_article_to_existing_event(app_db, keywords, settings, fakes):
    web, llm = fakes
    first = by_title(run(settings, web, [FLOOD_1, FLOOD_2, ELECTION, OPINION]))
    flood_id = first["Flood event"].id
    llm.calls.clear()

    events = run(settings, web, [FLOOD_2, FLOOD_3])

    # The new flood article joins the existing flood event instead of creating a new one.
    assert [e.id for e in events] == [flood_id]
    assert len(events[0].article_ids) == 3
    resolution = llm.calls_for(EventResolutionAgentResult)
    assert len(resolution) == 1
    assert '"E_' in resolution[0].user_text  # the existing event was offered to the model by short ref

    with app_db.connect() as conn:
        assert conn.execute("SELECT count(*) FROM events").fetchone()[0] == 2
        n_flood_articles = conn.execute(
            "SELECT count(*) FROM event_article_relationships WHERE event_id = %s", (flood_id,)
        ).fetchone()[0]
        assert n_flood_articles == 3
        assert conn.execute("SELECT count(*) FROM articles").fetchone()[0] == 5

    assert_no_db_uuids_sent(llm, db_ids(app_db))


def test_uuid_check_catches_a_leak():
    from langchain_core.messages import HumanMessage

    from tests.pipeline.fakes import LLMCall

    leaked = "01a2634f-4a42-7e89-a01b-85eebc7ac5ce"
    llm = FakeLLM()
    llm.calls.append(LLMCall(EventSummaryAgentResult, [HumanMessage(content=f"event {leaked.replace('-', '_')}")]))
    with pytest.raises(AssertionError, match="saw DB id"):
        assert_no_db_uuids_sent(llm, {leaked})


def test_no_search_results_returns_empty(app_db, settings, fakes):
    web, llm = fakes
    assert run(settings, web, []) == []
    assert llm.calls == []
