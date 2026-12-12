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

    def submit(self, request):
        self.submitted.append(request)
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


def titles(api, path="/v1/events", **params):
    response = api.get(path, params=params)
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


def test_user_crud_and_errors(api, stored):
    created = api.post("/v1/users", json={"username": "ana", "country_code": "my", "user_language": "en"})
    assert created.status_code == 201
    user = created.json()
    assert user["country_code"] == "MY"
    assert api.post("/v1/users", json={"username": "ana"}).status_code == 409
    assert api.post("/v1/users", json={"username": "bo", "country_code": "ZZ"}).status_code == 422
    assert api.post("/v1/users", json={"username": "bo", "country_code": "US-CA"}).status_code == 422  # not a country
    assert api.get(f"/v1/users/{user['id']}").json() == user
    patched = api.patch(f"/v1/users/{user['id']}", json={"country_code": "US"}).json()
    assert patched["country_code"] == "US" and patched["username"] == "ana"
    api.post("/v1/users", json={"username": "cy"})
    assert api.patch(f"/v1/users/{user['id']}", json={"username": "cy"}).status_code == 409
    missing = uuid4()
    for method, path in (("get", ""), ("patch", ""), ("delete", ""), ("get", "/subscriptions"), ("get", "/feed"),
                         ("put", "/locations/US"), ("put", "/keywords/medtop:04")):
        kwargs = {"json": {}} if method == "patch" else {}
        assert getattr(api, method)(f"/v1/users/{missing}{path}", **kwargs).status_code == 404, (method, path)
    assert api.delete(f"/v1/users/{user['id']}").status_code == 204
    assert api.get(f"/v1/users/{user['id']}").status_code == 404


def new_user(api, name="ana") -> str:
    return api.post("/v1/users", json={"username": name}).json()["id"]


def test_subscriptions(api, stored):
    uid = new_user(api)
    assert api.put(f"/v1/users/{uid}/keywords/medtop:0401", json={"interest_level": 0.8}).status_code == 204
    assert api.put(f"/v1/users/{uid}/keywords/medtop:nope").status_code == 422
    assert api.put(f"/v1/users/{uid}/locations/us-ca").status_code == 204
    assert api.put(f"/v1/users/{uid}/locations/ZZ").status_code == 422
    followed = api.put(f"/v1/users/{uid}/companies", json={"name": "NVIDIA Corporation"}).json()
    assert followed == {"id": str(stored["nvidia"]), "name": "Nvidia"}  # an existing company, by normalized name
    new = api.put(f"/v1/users/{uid}/companies", json={"name": "OpenAI", "aliases": ["Open AI"]}).json()
    assert new["name"] == "OpenAI"  # created before any event mentions it
    subs = api.get(f"/v1/users/{uid}/subscriptions").json()
    assert subs["keywords"] == [{"source_id": "medtop:0401", "label": "interest rates",
                                 "path": ["economy", "interest rates"], "interest_level": pytest.approx(0.8)}]
    assert subs["locations"] == [{"code": "US-CA", "name": "California", "kind": "subdivision"}]
    assert [c["name"] for c in subs["companies"]] == ["Nvidia", "OpenAI"]

    assert api.delete(f"/v1/users/{uid}/keywords/medtop:0401").status_code == 204
    assert api.delete(f"/v1/users/{uid}/locations/US-CA").status_code == 204
    assert api.delete(f"/v1/users/{uid}/companies/{new['id']}").status_code == 204
    subs = api.get(f"/v1/users/{uid}/subscriptions").json()
    assert subs["keywords"] == subs["locations"] == [] and [c["name"] for c in subs["companies"]] == ["Nvidia"]


def test_feed_matches_subscriptions_with_reasons(api, stored):
    uid = new_user(api)
    assert titles(api, f"/v1/users/{uid}/feed") == []  # no subscriptions, no events

    api.put(f"/v1/users/{uid}/keywords/medtop:04")  # economy: includes interest rates below it
    api.put(f"/v1/users/{uid}/locations/US-CA")  # a subdivision: not the country-level 'US jobs' on its own
    api.put(f"/v1/users/{uid}/locations/MY")  # a country: includes Selangor
    api.put(f"/v1/users/{uid}/companies", json={"name": "Nvidia"})
    feed = api.get(f"/v1/users/{uid}/feed").json()["events"]
    assert [e["title"] for e in feed] == ["CA chips", "US jobs", "KL launch"]
    by_title = {e["title"]: e["matched_by"] for e in feed}
    assert by_title["CA chips"] == [{"type": "company", "label": "Nvidia"}, {"type": "keyword", "label": "economy"},
                                    {"type": "location", "label": "California"}]
    assert by_title["US jobs"] == [{"type": "keyword", "label": "economy"}]
    assert by_title["KL launch"] == [{"type": "location", "label": "Malaysia"}]
    assert feed[0]["companies"] == [{"id": str(stored["nvidia"]), "name": "Nvidia"}]

    assert titles(api, f"/v1/users/{uid}/feed", since="2026-12-11T00:00:00Z") == ["CA chips"]
    assert titles(api, f"/v1/users/{uid}/feed", limit=1, offset=1) == ["US jobs"]

    api.put(f"/v1/users/{uid}/locations/US")  # now the whole country: adds 'TX storm', one reason per subscription
    feed = {e["title"]: e["matched_by"] for e in api.get(f"/v1/users/{uid}/feed").json()["events"]}
    assert "TX storm" in feed
    assert feed["CA chips"] == [{"type": "company", "label": "Nvidia"}, {"type": "keyword", "label": "economy"},
                                {"type": "location", "label": "California"},
                                {"type": "location", "label": "United States"}]


def test_subscription_job_queries(api, stored):
    assert api.post("/v1/jobs:subscriptions", json={}).status_code == 422  # nobody follows anything
    a, b = new_user(api, "a"), new_user(api, "b")
    for uid in (a, b):
        api.put(f"/v1/users/{uid}/companies", json={"name": "Nvidia"})
    api.put(f"/v1/users/{a}/locations/US-CA")
    api.put(f"/v1/users/{a}/locations/MY")
    api.put(f"/v1/users/{a}/companies", json={"name": "Anthropic"})
    response = api.post("/v1/jobs:subscriptions", json={"time_range": "pw"})
    assert response.status_code == 202
    (request,) = api.app.state.jobs.submitted
    # Most-followed first, then by text; capped at SUBSCRIPTION_MAX_QUERIES (3 here).
    assert request.query_list == ["Nvidia", "Anthropic", "California, United States"]
    assert (request.time_range, request.language) == ("pw", "en")
