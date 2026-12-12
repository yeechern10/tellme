"""Today: stored events ranked by the user's pinned and learned interests."""

from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.deps import get_settings
from app.api.v1 import api_router
from app.core.config import Settings
from app.db.connect_db import DirectDatabase
from app.db.init_locations_table import sync_locations
from app.db.interests import add_signals

pytestmark = pytest.mark.db

LOCATIONS = [
    {"code": "US", "name": "United States", "kind": "country", "country_code": "US", "parent_code": None,
     "subdivision_type": None},
    {"code": "US-TX", "name": "Texas", "kind": "subdivision", "country_code": "US", "parent_code": "US",
     "subdivision_type": "State"},
]


@pytest.fixture
def api(app_db):
    app = FastAPI()
    app.include_router(api_router)
    app.state.db = DirectDatabase()
    app.dependency_overrides[get_settings] = lambda: Settings(_env_file=None)
    with TestClient(app) as c:
        yield c


def new_user(api, name):
    body = api.post("/v1/auth/signup", json={"username": name, "password": "password-123"}).json()
    return body["user"]["id"], {"Authorization": f"Bearer {body['token']}"}


@pytest.fixture
def today(app_db, api):
    """User 'ana' follows Nvidia, has learned US-TX (2.0) and economy (1.0). Events:
    A Nvidia 0.2; B US-TX 0.9; C economy > rates 0.5; D nothing; E Nvidia, updated two days ago."""
    uid, h = new_user(api, "ana")
    with app_db.connect() as conn:
        sync_locations(conn, LOCATIONS)
        economy = conn.execute("INSERT INTO keywords (source_id, label) VALUES ('medtop:04', 'economy') "
                               "RETURNING id").fetchone()[0]
        rates = conn.execute("INSERT INTO keywords (source_id, label, parent_id) VALUES ('medtop:0401', "
                             "'interest rates', %s) RETURNING id", (economy,)).fetchone()[0]
        nvidia = conn.execute("INSERT INTO companies (name, normalized_name) VALUES ('Nvidia', 'nvidia') "
                              "RETURNING id").fetchone()[0]

        def event(title, importance, age="0 hours"):
            return conn.execute(
                "INSERT INTO events (title, summary, importance_score, published_at_range_start, "
                "published_at_range_end, last_updated) VALUES (%s, 's', %s, now() - %s::interval, "
                "now() - %s::interval, now() - %s::interval) RETURNING id",
                (title, importance, age, age, age)).fetchone()[0]

        a, b, c, _d, e = (event("A", 0.2), event("B", 0.9), event("C", 0.5), event("D", 0.8),
                          event("E", 0.9, "2 days"))
        for ev in (a, e):
            conn.execute("INSERT INTO event_companies (event_id, company_id) VALUES (%s, %s)", (ev, nvidia))
        conn.execute("INSERT INTO event_locations (event_id, location_code) VALUES (%s, 'US-TX')", (b,))
        conn.execute("INSERT INTO event_keyword_relationships (event_id, keyword_id) VALUES (%s, %s)", (c, rates))
        conn.execute("INSERT INTO user_companies (user_id, company_id) VALUES (%s, %s)", (uid, nvidia))
        cur = conn.cursor()
        add_signals(cur, uid, [("location", "US-TX")], 2.0, 30)
        add_signals(cur, uid, [("keyword", str(economy))], 1.0, 30)
    return uid, h


def test_today_ranks_pinned_and_learned(api, today):
    uid, h = today
    events = api.get(f"/v1/users/{uid}/today", headers=h).json()["events"]
    assert [e["title"] for e in events] == ["B", "A", "C"]  # B 0.7*1.4=0.98; A 1*0.7=0.7; C 0.35*1.0=0.35
    assert [round(e["rank"], 2) for e in events] == [0.98, 0.7, 0.35]
    assert events[0]["matched_by"] == [{"type": "location", "label": "Texas", "how": "learned"}]
    assert events[1]["matched_by"] == [{"type": "company", "label": "Nvidia", "how": "pinned"}]


def test_today_since_and_ownership(api, today):
    uid, h = today
    since = "2000-01-01T00:00:00Z"
    titles = [e["title"] for e in api.get(f"/v1/users/{uid}/today", params={"since": since}, headers=h)
              .json()["events"]]
    assert "E" in titles
    assert api.get(f"/v1/users/{uuid4()}/today", headers=h).status_code == 403


def test_today_empty_for_user_without_interests(api, today):
    bare, bare_h = new_user(api, "bob")
    assert api.get(f"/v1/users/{bare}/today", headers=bare_h).json() == {"events": []}


def test_pinned_wins_over_learned_for_the_same_topic(api, today, app_db):
    uid, h = today
    api.put(f"/v1/users/{uid}/locations/US-TX", headers=h)
    b = api.get(f"/v1/users/{uid}/today", headers=h).json()["events"][0]
    assert b["title"] == "B" and b["matched_by"] == [{"type": "location", "label": "Texas", "how": "pinned"}]
