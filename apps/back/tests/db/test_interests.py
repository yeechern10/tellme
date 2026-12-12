"""Learned interests: signals, decay, topic resolution, the interests API and browsing signals."""

import hashlib
import math
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from psycopg.rows import dict_row

from app.api.deps import get_settings
from app.api.v1 import api_router
from app.core.config import Settings
from app.core.interests import resolve_company, resolve_keyword, resolve_location
from app.db.connect_db import DirectDatabase
from app.db.init_locations_table import sync_locations
from app.db.interests import add_signals, forget_topic, learned_topics

pytestmark = pytest.mark.db

DIM = 1024
LOCATIONS = [
    {"code": "US", "name": "United States", "kind": "country", "country_code": "US", "parent_code": None,
     "subdivision_type": None},
    {"code": "MY", "name": "Malaysia", "kind": "country", "country_code": "MY", "parent_code": None,
     "subdivision_type": None},
    {"code": "US-CA", "name": "California", "kind": "subdivision", "country_code": "US", "parent_code": "US",
     "subdivision_type": "State"},
]


def word_vector(text: str) -> list[float]:
    """One axis per lower-cased text: equal texts have cosine similarity 1, different texts ~0."""
    vec = [0.0] * DIM
    vec[int(hashlib.sha256(text.strip().lower().encode()).hexdigest(), 16) % (DIM - 1)] = 1.0
    vec[DIM - 1] = 0.05
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec]


class WordEmbeddings:
    def embed_documents(self, texts):
        return [word_vector(t) for t in texts]


@pytest.fixture
def world(app_db):
    """Locations, keywords 'economy' > 'interest rates' (embedded by label), company Nvidia and one event
    tagged Nvidia, US-CA and 'interest rates'."""
    with app_db.connect() as conn:
        sync_locations(conn, LOCATIONS)
        economy = conn.execute("INSERT INTO keywords (source_id, label, embedding) VALUES ('medtop:04', 'economy', "
                               "%s::vector) RETURNING id", (word_vector("economy"),)).fetchone()[0]
        rates = conn.execute("INSERT INTO keywords (source_id, label, parent_id, embedding) VALUES ('medtop:0401', "
                             "'interest rates', %s, %s::vector) RETURNING id",
                             (economy, word_vector("interest rates"))).fetchone()[0]
        nvidia = conn.execute("INSERT INTO companies (name, normalized_name) VALUES ('Nvidia', 'nvidia') "
                              "RETURNING id").fetchone()[0]
        event = conn.execute("INSERT INTO events (title, summary, importance_score, published_at_range_start, "
                             "published_at_range_end) "
                             "VALUES ('CA chips', 's', 0.5, now(), now()) RETURNING id").fetchone()[0]
        conn.execute("INSERT INTO event_locations (event_id, location_code) VALUES (%s, 'US-CA')", (event,))
        conn.execute("INSERT INTO event_companies (event_id, company_id) VALUES (%s, %s)", (event, nvidia))
        conn.execute("INSERT INTO event_keyword_relationships (event_id, keyword_id) VALUES (%s, %s)", (event, rates))
    return {"economy": economy, "rates": rates, "nvidia": nvidia, "event": event}


@pytest.fixture
def api(app_db):
    app = FastAPI()
    app.include_router(api_router)
    app.state.db = DirectDatabase()
    app.state.embedding_model = WordEmbeddings()
    app.dependency_overrides[get_settings] = lambda: Settings(_env_file=None)
    with TestClient(app) as c:
        yield c


def new_user(api, name="ana"):
    body = api.post("/v1/auth/signup", json={"username": name, "password": "password-123"}).json()
    return body["user"]["id"], {"Authorization": f"Bearer {body['token']}"}


def learned(app_db, uid):
    with app_db.connect() as conn:
        return {(r["topic_type"], r["label"]): round(r["score"], 2)
                for r in learned_topics(conn.cursor(row_factory=dict_row), uid, 30)}


def test_signals_accumulate_once_per_call_and_decay(app_db, world, api):
    uid, _ = new_user(api)
    nvidia = str(world["nvidia"])
    with app_db.connect() as conn:
        cur = conn.cursor(row_factory=dict_row)
        add_signals(cur, uid, [("company", nvidia), ("company", nvidia)], 1.0, 30)  # duplicate counted once
        conn.execute("UPDATE user_topic_interest SET updated_at = now() - interval '30 days'")
        add_signals(cur, uid, [("company", nvidia)], 1.0, 30)
        [row] = learned_topics(cur, uid, 30)
    assert row["score"] == pytest.approx(1.5, abs=0.01) and row["label"] == "Nvidia"
    assert row["topic_type"] == "company" and row["topic_key"] == nvidia


def test_learned_topics_are_sorted_and_limited(app_db, world, api):
    uid, _ = new_user(api)
    with app_db.connect() as conn:
        cur = conn.cursor(row_factory=dict_row)
        add_signals(cur, uid, [("location", "MY")], 2.0, 30)
        add_signals(cur, uid, [("keyword", str(world["rates"]))], 3.0, 30)
        add_signals(cur, uid, [("company", str(uuid4()))], 9.0, 30)  # a company that no longer exists: skipped
        assert [r["label"] for r in learned_topics(cur, uid, 30)] == ["interest rates", "Malaysia"]
        assert [r["label"] for r in learned_topics(cur, uid, 30, limit=1)] == ["interest rates"]
        assert forget_topic(cur, uid, "location", "MY") and not forget_topic(cur, uid, "location", "MY")


def test_resolve_location(app_db, world):
    with app_db.connect() as conn:
        cur = conn.cursor(row_factory=dict_row)
        assert resolve_location(cur, "malaysia") == "MY"
        assert resolve_location(cur, " us-ca ") == "US-CA"
        assert resolve_location(cur, "US-ZZ") == "US"  # unknown subdivision: its country
        assert resolve_location(cur, "California, United States") == "US-CA"
        assert resolve_location(cur, "Atlantis") is None


def test_resolve_keyword_and_company(app_db, world):
    with app_db.connect() as conn:
        cur = conn.cursor(row_factory=dict_row)
        assert resolve_keyword(cur, "Interest Rates", WordEmbeddings(), 0.55) == world["rates"]
        assert resolve_keyword(cur, "volcanoes", WordEmbeddings(), 0.55) is None
        assert resolve_company(cur, "NVIDIA Corp.", create=False) == world["nvidia"]
        assert resolve_company(cur, "NewCo", create=False) is None
        newco = resolve_company(cur, "NewCo", create=True)
        assert newco is not None and resolve_company(cur, "newco", create=False) == newco


def test_event_filters_and_views_record_signals_only_with_a_token(app_db, world, api):
    uid, h = new_user(api)
    assert api.get("/v1/events", params={"company": "Nvidia"}).status_code == 200
    assert learned(app_db, uid) == {}
    assert api.get("/v1/events", params={"company": "Nvidia", "keyword": "medtop:04"}, headers=h).status_code == 200
    assert learned(app_db, uid) == {("company", "Nvidia"): 0.5, ("keyword", "economy"): 0.5}
    assert api.get(f"/v1/events/{world['event']}", headers=h).status_code == 200
    assert learned(app_db, uid) == {("company", "Nvidia"): 0.8, ("keyword", "economy"): 0.5,
                                    ("location", "California"): 0.3}  # views credit no keywords
    assert api.get("/v1/events", headers={"Authorization": "Bearer nonsense"}).status_code == 200  # still open


def test_interests_api(app_db, world, api):
    uid, h = new_user(api)
    api.put(f"/v1/users/{uid}/locations/US", headers=h)
    api.get("/v1/events", params={"company": "Nvidia"}, headers=h)
    body = api.get(f"/v1/users/{uid}/interests", headers=h).json()
    assert [loc["code"] for loc in body["pinned"]["locations"]] == ["US"]
    assert body["learned"] == [{"type": "company", "key": str(world["nvidia"]), "label": "Nvidia",
                                "score": pytest.approx(0.5, abs=0.01)}]
    path = f"/v1/users/{uid}/interests/company/{world['nvidia']}"
    assert api.delete(path, headers=h).status_code == 204
    assert api.delete(path, headers=h).status_code == 404
    assert api.get(f"/v1/users/{uuid4()}/interests", headers=h).status_code == 403


def test_import_pins_what_it_matches(app_db, world, api):
    uid, h = new_user(api)
    api.put(f"/v1/users/{uid}/companies", json={"name": "Nvidia"}, headers=h)
    text = ("TELLME-INTERESTS v1\ncompanies: Nvidia; NewCo\nlocations: Malaysia; Atlantis\n"
            "topics: interest rates; volcanoes")
    items = api.post(f"/v1/users/{uid}/interests:import", json={"text": text}, headers=h).json()["items"]
    assert [(i["type"], i["text"], i["status"]) for i in items] == [
        ("company", "Nvidia", "already"), ("company", "NewCo", "added"),
        ("location", "Malaysia", "added"), ("location", "Atlantis", "not_matched"),
        ("keyword", "interest rates", "added"), ("keyword", "volcanoes", "not_matched")]
    subs = api.get(f"/v1/users/{uid}/subscriptions", headers=h).json()
    assert sorted(c["name"] for c in subs["companies"]) == ["NewCo", "Nvidia"]
    assert [loc["code"] for loc in subs["locations"]] == ["MY"]
    assert [k["source_id"] for k in subs["keywords"]] == ["medtop:0401"]
    bad = api.post(f"/v1/users/{uid}/interests:import", json={"text": "companies: Nvidia"}, headers=h)
    assert bad.status_code == 422


def test_export_prompt_route(api):
    assert "TELLME-INTERESTS v1" in api.get("/v1/interests:export-prompt").json()["prompt"]
