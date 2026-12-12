"""Phase 8: the read endpoints the UI uses: filtered event list, one event, the keyword tree."""

from datetime import UTC, datetime
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.v1 import api_router
from app.db.connect_db import DirectDatabase

pytestmark = pytest.mark.db

T = [datetime(2026, 12, d, 9, tzinfo=UTC) for d in (8, 9, 10)]


@pytest.fixture
def api(app_db):
    app = FastAPI()
    app.include_router(api_router)
    app.state.db = DirectDatabase()
    with TestClient(app) as c:
        yield c


@pytest.fixture
def stored(app_db):
    """Economy > Interest rates, and Politics; three summarized events and one not yet summarized."""
    with app_db.connect() as conn:
        def keyword(source_id, label, parent=None):
            return conn.execute("INSERT INTO keywords (source_id, label, parent_id) VALUES (%s, %s, %s) RETURNING id",
                                (source_id, label, parent)).fetchone()[0]

        def event(title, end, importance, *keywords):
            eid = conn.execute("""INSERT INTO events (title, summary, importance_score, published_at_range_start,
                                  published_at_range_end) VALUES (%s, 's', %s, %s, %s) RETURNING id""",
                               (title, importance, T[0], end)).fetchone()[0]
            for k in keywords:
                conn.execute("INSERT INTO event_keyword_relationships (event_id, keyword_id, relevance_score) "
                             "VALUES (%s, %s, 0.9)", (eid, k))
            return eid

        economy = keyword("medtop:04", "economy")
        rates = keyword("medtop:0401", "interest rates", economy)
        politics = keyword("medtop:11", "politics")
        ids = {
            "rate cut": event("Rate cut", T[2], 0.9, rates),
            "budget": event("Budget vote", T[1], 0.6, economy, politics),
            "election": event("Election", T[0], 0.3, politics),
        }
        conn.execute("INSERT INTO events (title) VALUES ('Unsummarized')")
        late = conn.execute("INSERT INTO articles (title, link, published_at) VALUES ('Late', 'https://b.test', %s) "
                            "RETURNING id", (T[2],)).fetchone()[0]
        early = conn.execute("INSERT INTO articles (title, link, published_at) VALUES ('Early', 'https://a.test', %s) "
                             "RETURNING id", (T[0],)).fetchone()[0]
        for article in (late, early):
            conn.execute("INSERT INTO event_article_relationships VALUES (%s, %s)", (ids["rate cut"], article))
    return ids


def titles(api, **params):
    return [e["title"] for e in api.get("/v1/events", params=params).json()["events"]]


def test_event_list_filters(api, stored):
    assert titles(api) == ["Rate cut", "Budget vote", "Election"]
    assert titles(api, keyword="medtop:04") == ["Rate cut", "Budget vote"]  # includes keywords below economy
    assert titles(api, keyword="medtop:0401") == ["Rate cut"]
    assert titles(api, keyword="medtop:unknown") == []
    assert titles(api, min_importance=0.5) == ["Rate cut", "Budget vote"]
    assert titles(api, since="2026-12-09T00:00:00Z", until="2026-12-09T23:59:59Z") == ["Budget vote"]
    assert titles(api, limit=1, offset=1) == ["Budget vote"]
    assert api.get("/v1/events", params={"min_importance": 2}).status_code == 422


def test_event_detail_has_id_articles_oldest_first_and_keyword_paths(api, stored):
    listed = api.get("/v1/events", params={"limit": 1}).json()["events"][0]
    assert listed["id"] == str(stored["rate cut"])
    detail = api.get(f"/v1/events/{stored['rate cut']}").json()
    assert detail == listed
    assert [a["title"] for a in detail["articles"]] == ["Early", "Late"]
    assert detail["keywords"] == [{"label": "interest rates", "path": ["economy", "interest rates"]}]
    assert api.get(f"/v1/events/{uuid4()}").status_code == 404
    assert api.get("/v1/events/not-a-uuid").status_code == 422


def test_keyword_tree_counts_events_including_descendants(api, stored):
    nodes = {n["source_id"]: n for n in api.get("/v1/keywords").json()}
    assert list(nodes) == ["medtop:04", "medtop:0401", "medtop:11"]  # depth-first
    assert nodes["medtop:04"] == {"source_id": "medtop:04", "label": "economy", "parent_source_id": None,
                                  "depth": 1, "path": ["economy"], "event_count": 2}
    assert nodes["medtop:0401"]["parent_source_id"] == "medtop:04"
    assert nodes["medtop:0401"]["path"] == ["economy", "interest rates"]
    assert nodes["medtop:11"]["event_count"] == 2
    for source_id, node in nodes.items():  # the count matches what the filter returns
        assert node["event_count"] == len(titles(api, keyword=source_id))


def test_keyword_tree_used_only(api, app_db, stored):
    with app_db.connect() as conn:
        conn.execute("INSERT INTO keywords (source_id, label) VALUES ('medtop:99', 'unused')")
    assert "medtop:99" in {n["source_id"] for n in api.get("/v1/keywords").json()}
    assert "medtop:99" not in {n["source_id"] for n in api.get("/v1/keywords", params={"used": True}).json()}
