"""Users, subscriptions, the feed, location/company filters and counts, and the subscription-search job."""

from datetime import UTC, datetime
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.deps import get_settings
from app.api.v1 import api_router
from app.core.config import Settings
from app.db.connect_db import DirectDatabase
from app.db.init_locations_table import sync_locations

pytestmark = pytest.mark.db

T = [datetime(2026, 12, d, 9, tzinfo=UTC) for d in (8, 9, 10, 11)]

LOCATIONS = [
    {"code": c, "name": n, "kind": "country", "country_code": c, "parent_code": None, "subdivision_type": None}
    for c, n in (("US", "United States"), ("MY", "Malaysia"))
] + [
    {"code": c, "name": n, "kind": "subdivision", "country_code": c[:2], "parent_code": c[:2],
     "subdivision_type": "State"}
    for c, n in (("US-CA", "California"), ("US-TX", "Texas"), ("MY-10", "Selangor"))
]


class FakeJobs:
    def __init__(self):
        self.submitted = []

    def submit(self, request, user_id=None):
        self.submitted.append((request, user_id))
        return {"id": uuid4(), "status": "queued"}, True


@pytest.fixture
def api(app_db):
    app = FastAPI()
    app.include_router(api_router)
    app.state.db = DirectDatabase()
    app.state.jobs = FakeJobs()
    app.dependency_overrides[get_settings] = lambda: Settings(_env_file=None, SUBSCRIPTION_MAX_QUERIES=3)
    with TestClient(app) as c:
        yield c


@pytest.fixture
def stored(app_db):
    """Locations, a keyword tree (economy > rates), companies and four listable events:
    - 'CA chips': US-CA, Nvidia, rates (T3)
    - 'US jobs': US (country level), economy (T2)
    - 'TX storm': US-TX (T1)
    - 'KL launch': MY-10, Anthropic (T0)"""
    with app_db.connect() as conn:
        sync_locations(conn, LOCATIONS)
        economy = conn.execute("INSERT INTO keywords (source_id, label) VALUES ('medtop:04', 'economy') "
                               "RETURNING id").fetchone()[0]
        rates = conn.execute("INSERT INTO keywords (source_id, label, parent_id) VALUES ('medtop:0401', "
                             "'interest rates', %s) RETURNING id", (economy,)).fetchone()[0]

        def company(name, aliases=()):
            return conn.execute("INSERT INTO companies (name, normalized_name, aliases, normalized_aliases) "
                                "VALUES (%s, lower(%s), %s, %s) RETURNING id",
                                (name, name, list(aliases), [a.lower() for a in aliases])).fetchone()[0]

        nvidia, anthropic = company("Nvidia", ["Team Green"]), company("Anthropic")

        def event(title, end, locations=(), companies=(), keywords=()):
            eid = conn.execute("""INSERT INTO events (title, summary, importance_score, published_at_range_start,
                                  published_at_range_end) VALUES (%s, 's', 0.5, %s, %s) RETURNING id""",
                               (title, T[0], end)).fetchone()[0]
            for code in locations:
                conn.execute("INSERT INTO event_locations VALUES (%s, %s)", (eid, code))
            for c in companies:
                conn.execute("INSERT INTO event_companies VALUES (%s, %s)", (eid, c))
            for k in keywords:
                conn.execute("INSERT INTO event_keyword_relationships (event_id, keyword_id, relevance_score) "
                             "VALUES (%s, %s, 0.9)", (eid, k))
            return eid

        ids = {
            "CA chips": event("CA chips", T[3], ["US-CA", "US"], [nvidia], [rates]),
            "US jobs": event("US jobs", T[2], ["US"], keywords=[economy]),
            "TX storm": event("TX storm", T[1], ["US-TX"]),
            "KL launch": event("KL launch", T[0], ["MY-10"], [anthropic]),
        }
        unlisted = conn.execute("INSERT INTO events (title) VALUES ('Unsummarized') RETURNING id").fetchone()[0]
        conn.execute("INSERT INTO event_locations VALUES (%s, 'US')", (unlisted,))
    return {**ids, "nvidia": nvidia, "anthropic": anthropic}


def titles(api, path="/v1/events", headers=None, **params):
    response = api.get(path, params=params, headers=headers)
    assert response.status_code == 200, response.text
    return [e["title"] for e in response.json()["events"]]


def test_event_filters_by_location_and_company(api, stored):
    assert titles(api, location="US") == ["CA chips", "US jobs", "TX storm"]  # country + its subdivisions
    assert titles(api, location="us-ca") == ["CA chips"]  # a subdivision matches only itself
    assert titles(api, location="MY") == ["KL launch"]
    assert titles(api, company="NVIDIA Corp.") == ["CA chips"]
    assert titles(api, company="team green") == ["CA chips"]  # by alias
    assert titles(api, location="US", company="Anthropic") == []  # known but no event matches both
    assert titles(api, location="US", keyword="medtop:04") == ["CA chips", "US jobs"]
    assert api.get("/v1/events", params={"location": "ZZ"}).status_code == 422
    assert api.get("/v1/events", params={"company": "Unknown Co"}).status_code == 422


def test_stored_events_carry_locations_and_companies(api, stored):
    detail = api.get(f"/v1/events/{stored['CA chips']}").json()
    assert detail["locations"] == [{"code": "US", "name": "United States", "kind": "country"},
                                   {"code": "US-CA", "name": "California", "kind": "subdivision"}]
    assert detail["companies"] == [{"id": str(stored["nvidia"]), "name": "Nvidia"}]


def test_location_counts_are_distinct_events(api, stored):
    nodes = {n["code"]: n for n in api.get("/v1/locations").json()}
    assert list(nodes) == ["MY", "MY-10", "US", "US-CA", "US-TX"]  # country by name, then its subdivisions
    # 'CA chips' is tagged US and US-CA: counted once for US. The unlisted event is not counted.
    assert {c: n["event_count"] for c, n in nodes.items()} == {"MY": 1, "MY-10": 1, "US": 3, "US-CA": 1, "US-TX": 1}
    for code, node in nodes.items():  # the count matches what the filter returns
        assert node["event_count"] == len(titles(api, location=code))
    assert nodes["US-CA"]["parent_code"] == "US"


def test_location_and_company_lists_used_only(api, app_db, stored):
    with app_db.connect() as conn:
        sync_locations(conn, [*LOCATIONS, {"code": "FR", "name": "France", "kind": "country", "country_code": "FR",
                                           "parent_code": None, "subdivision_type": None}])
        conn.execute("INSERT INTO companies (name, normalized_name) VALUES ('Idle', 'idle')")
    assert "FR" in {n["code"] for n in api.get("/v1/locations").json()}
    assert "FR" not in {n["code"] for n in api.get("/v1/locations", params={"used": True}).json()}
    companies = api.get("/v1/companies").json()
    assert [c["name"] for c in companies] == ["Anthropic", "Nvidia", "Idle"]  # most events first, then name
    assert [c["name"] for c in api.get("/v1/companies", params={"used": True}).json()] == ["Anthropic", "Nvidia"]
    assert [c["name"] for c in api.get("/v1/companies", params={"query": "green"}).json()] == ["Nvidia"]


def new_user(api, name="ana", **profile) -> tuple[str, dict]:
    """Sign up; returns the user id and the headers that act as that user."""
    response = api.post("/v1/auth/signup", json={"username": name, "password": "password-123", **profile})
    assert response.status_code == 201, response.text
    body = response.json()
    return body["user"]["id"], {"Authorization": f"Bearer {body['token']}"}


def test_user_crud_and_errors(api, stored):
    uid, h = new_user(api, "ana", country_code="my", user_language="en")
    user = api.get(f"/v1/users/{uid}", headers=h).json()
    assert user["country_code"] == "MY" and user["username"] == "ana" and "password_hash" not in user
    assert api.post("/v1/auth/signup", json={"username": "bob", "password": "password-123",
                                              "country_code": "ZZ"}).status_code == 422
    assert api.post("/v1/auth/signup", json={"username": "bob", "password": "password-123",
                                              "country_code": "US-CA"}).status_code == 422  # not a country
    patched = api.patch(f"/v1/users/{uid}", json={"country_code": "US"}, headers=h).json()
    assert patched["country_code"] == "US" and patched["username"] == "ana"
    new_user(api, "cyd")
    assert api.patch(f"/v1/users/{uid}", json={"username": "CYD"}, headers=h).status_code == 409  # any case
    assert api.patch(f"/v1/users/{uid}", json={"username": "admin"}, headers=h).status_code == 422  # reserved
    assert api.patch(f"/v1/users/{uid}", json={"username": " Ana.New "}, headers=h).json()["username"] == "ana.new"
    other = str(uuid4())  # a user id that is not the caller's, existing or not: 403, never a 404 probe
    for method, path in (("get", ""), ("patch", ""), ("delete", ""), ("get", "/subscriptions"), ("get", "/feed"),
                         ("put", "/locations/US"), ("put", "/keywords/medtop:04")):
        kwargs = {"json": {}} if method == "patch" else {}
        assert getattr(api, method)(f"/v1/users/{other}{path}", headers=h, **kwargs).status_code == 403
        assert getattr(api, method)(f"/v1/users/{uid}{path}", **kwargs).status_code == 401  # no token
    assert api.delete(f"/v1/users/{uid}", headers=h).status_code == 204
    assert api.get(f"/v1/users/{uid}", headers=h).status_code == 401  # its sessions went with it


def test_subscriptions(api, stored):
    uid, h = new_user(api)
    assert api.put(f"/v1/users/{uid}/keywords/medtop:0401", json={"interest_level": 0.8}, headers=h).status_code == 204
    assert api.put(f"/v1/users/{uid}/keywords/medtop:nope", headers=h).status_code == 422
    assert api.put(f"/v1/users/{uid}/locations/us-ca", headers=h).status_code == 204
    assert api.put(f"/v1/users/{uid}/locations/ZZ", headers=h).status_code == 422
    followed = api.put(f"/v1/users/{uid}/companies", json={"name": "NVIDIA Corporation"}, headers=h).json()
    assert followed == {"id": str(stored["nvidia"]), "name": "Nvidia"}  # an existing company, by normalized name
    new = api.put(f"/v1/users/{uid}/companies", json={"name": "OpenAI", "aliases": ["Open AI"]}, headers=h).json()
    assert new["name"] == "OpenAI"  # created before any event mentions it
    subs = api.get(f"/v1/users/{uid}/subscriptions", headers=h).json()
    assert subs["keywords"] == [{"source_id": "medtop:0401", "label": "interest rates",
                                 "path": ["economy", "interest rates"], "interest_level": pytest.approx(0.8)}]
    assert subs["locations"] == [{"code": "US-CA", "name": "California", "kind": "subdivision"}]
    assert [c["name"] for c in subs["companies"]] == ["Nvidia", "OpenAI"]

    assert api.delete(f"/v1/users/{uid}/keywords/medtop:0401", headers=h).status_code == 204
    assert api.delete(f"/v1/users/{uid}/locations/US-CA", headers=h).status_code == 204
    assert api.delete(f"/v1/users/{uid}/companies/{new['id']}", headers=h).status_code == 204
    subs = api.get(f"/v1/users/{uid}/subscriptions", headers=h).json()
    assert subs["keywords"] == subs["locations"] == [] and [c["name"] for c in subs["companies"]] == ["Nvidia"]


def test_feed_matches_subscriptions_with_reasons(api, stored):
    uid, h = new_user(api)
    assert titles(api, f"/v1/users/{uid}/feed", headers=h) == []  # no subscriptions, no events

    api.put(f"/v1/users/{uid}/keywords/medtop:04", headers=h)  # economy: includes interest rates below it
    api.put(f"/v1/users/{uid}/locations/US-CA", headers=h)  # a subdivision: not the country-level 'US jobs' on its own
    api.put(f"/v1/users/{uid}/locations/MY", headers=h)  # a country: includes Selangor
    api.put(f"/v1/users/{uid}/companies", json={"name": "Nvidia"}, headers=h)
    feed = api.get(f"/v1/users/{uid}/feed", headers=h).json()["events"]
    assert [e["title"] for e in feed] == ["CA chips", "US jobs", "KL launch"]
    by_title = {e["title"]: e["matched_by"] for e in feed}
    assert by_title["CA chips"] == [{"type": "company", "label": "Nvidia"}, {"type": "keyword", "label": "economy"},
                                    {"type": "location", "label": "California"}]
    assert by_title["US jobs"] == [{"type": "keyword", "label": "economy"}]
    assert by_title["KL launch"] == [{"type": "location", "label": "Malaysia"}]
    assert feed[0]["companies"] == [{"id": str(stored["nvidia"]), "name": "Nvidia"}]

    assert titles(api, f"/v1/users/{uid}/feed", headers=h, since="2026-12-11T00:00:00Z") == ["CA chips"]
    assert titles(api, f"/v1/users/{uid}/feed", headers=h, limit=1, offset=1) == ["US jobs"]

    api.put(f"/v1/users/{uid}/locations/US", headers=h)  # now the whole country: adds 'TX storm', one reason per subscription
    feed = {e["title"]: e["matched_by"] for e in api.get(f"/v1/users/{uid}/feed", headers=h).json()["events"]}
    assert "TX storm" in feed
    assert feed["CA chips"] == [{"type": "company", "label": "Nvidia"}, {"type": "keyword", "label": "economy"},
                                {"type": "location", "label": "California"},
                                {"type": "location", "label": "United States"}]


def test_subscription_job_queries(api, stored):
    assert api.post("/v1/jobs:subscriptions", json={}).status_code == 401  # paid: needs a session
    a, ha = new_user(api, "amy")
    b, hb = new_user(api, "ben")
    assert api.post("/v1/jobs:subscriptions", json={}, headers=ha).status_code == 422  # amy follows nothing yet
    api.put(f"/v1/users/{b}/companies", json={"name": "OpenAI"}, headers=hb)  # ben's: never in amy's job
    api.put(f"/v1/users/{b}/locations/US-TX", headers=hb)
    api.put(f"/v1/users/{a}/companies", json={"name": "Nvidia"}, headers=ha)
    api.put(f"/v1/users/{a}/locations/US-CA", headers=ha)
    api.put(f"/v1/users/{a}/locations/MY", headers=ha)
    api.put(f"/v1/users/{a}/companies", json={"name": "Anthropic"}, headers=ha)
    response = api.post("/v1/jobs:subscriptions", json={"time_range": "pw"}, headers=ha)
    assert response.status_code == 202
    ((request, submitter),) = api.app.state.jobs.submitted
    # Only the caller's follows: companies first, then locations, each by text; capped (3 here).
    assert request.query_list == ["Anthropic", "Nvidia", "California, United States"]
    assert (request.time_range, request.language) == ("pw", "en")
    assert str(submitter) == a


def test_email_can_be_changed_and_cleared(api, stored):
    uid, h = new_user(api, "ana", email="a@x.com")
    assert api.patch(f"/v1/users/{uid}", json={"email": "B@x.com"}, headers=h).json()["email"] == "b@x.com"
    assert api.patch(f"/v1/users/{uid}", json={"email": ""}, headers=h).json()["email"] is None
    new_user(api, "bob", email="bob@x.com")
    assert api.patch(f"/v1/users/{uid}", json={"email": "BOB@x.com"}, headers=h).status_code == 409
    assert api.patch(f"/v1/users/{uid}", json={"email": "bad"}, headers=h).status_code == 422


def test_onboarding_needs_the_minimum_follows(api, stored):  # ONBOARDING_MIN_FOLLOWS default 3
    uid, h = new_user(api)
    assert api.get(f"/v1/users/{uid}", headers=h).json()["onboarded_at"] is None
    api.put(f"/v1/users/{uid}/keywords/medtop:04", headers=h)
    api.put(f"/v1/users/{uid}/locations/US", headers=h)
    short = api.post(f"/v1/users/{uid}/onboarding:complete", headers=h)
    assert short.status_code == 422 and "3" in short.json()["detail"]
    api.put(f"/v1/users/{uid}/companies", json={"name": "Nvidia"}, headers=h)
    first = api.post(f"/v1/users/{uid}/onboarding:complete", headers=h).json()["onboarded_at"]
    assert first is not None
    assert api.post(f"/v1/users/{uid}/onboarding:complete", headers=h).json()["onboarded_at"] == first
    assert api.post(f"/v1/users/{uuid4()}/onboarding:complete", headers=h).status_code == 403
