"""The daily digest: one shared build over everyone's topics, then email deliveries that never repeat."""

import logging
import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from psycopg.rows import dict_row

from app.api.deps import get_settings
from app.api.v1 import api_router
from app.core import digest
from app.core.config import Settings
from app.core.jobs import JobRunner, JobStore
from app.core.pipeline import BuildResult
from app.db.connect_db import DirectDatabase
from app.db.init_locations_table import sync_locations
from app.db.interests import add_signals
from tests.db.test_today import LOCATIONS

pytestmark = pytest.mark.db
LOG = logging.getLogger("test_digest")
SETTINGS = Settings(_env_file=None, DIGEST_SERVICE_TOKEN="secret-token")


class FakeMailer:
    def __init__(self, fail_for=()):
        self.sent, self.fail_for = [], set(fail_for)

    def send(self, to, subject, text, html):
        if to in self.fail_for:
            raise OSError("smtp refused")
        self.sent.append((to, subject, text))


@pytest.fixture
def world(app_db):
    """Nvidia (company) and Texas (US-TX); events 'Chips' (Nvidia) and 'Storm' (US-TX)."""
    with app_db.connect() as conn:
        sync_locations(conn, LOCATIONS)
        nvidia = conn.execute("INSERT INTO companies (name, normalized_name) VALUES ('Nvidia', 'nvidia') "
                              "RETURNING id").fetchone()[0]

        def event(title):
            return conn.execute("INSERT INTO events (title, summary, importance_score, published_at_range_start, "
                                "published_at_range_end) VALUES (%s, 's', 0.5, now(), now()) RETURNING id",
                                (title,)).fetchone()[0]

        chips, storm = event("Chips"), event("Storm")
        conn.execute("INSERT INTO event_companies (event_id, company_id) VALUES (%s, %s)", (chips, nvidia))
        conn.execute("INSERT INTO event_locations (event_id, location_code) VALUES (%s, 'US-TX')", (storm,))
    return {"nvidia": nvidia, "chips": chips, "storm": storm}


def user(app_db, name, email=None, follows_nvidia=False, learned_texas=False):
    with app_db.connect() as conn:
        uid = conn.execute("INSERT INTO users (username, email) VALUES (%s, %s) RETURNING id",
                           (name, email)).fetchone()[0]
        if follows_nvidia:
            conn.execute("INSERT INTO user_companies (user_id, company_id) SELECT %s, id FROM companies", (uid,))
        if learned_texas:
            add_signals(conn.cursor(), uid, [("location", "US-TX")], 1.0, 30)
    return uid


def new_run(app_db):
    with app_db.connect() as conn:
        return conn.execute("INSERT INTO digest_runs (build_status, delivery_status) VALUES ('succeeded', "
                            "'succeeded') RETURNING id").fetchone()[0]


def deliver(app_db, mailer):
    return digest.deliver_digest(DirectDatabase(), SETTINGS, new_run(app_db), mailer, LOG)


def test_each_user_gets_their_own_queries_follows_first(app_db, world):
    ana = user(app_db, "ana", follows_nvidia=True, learned_texas=True)
    bob = user(app_db, "bob", learned_texas=True)
    cyd = user(app_db, "cyd")  # no topics: no build
    with app_db.connect() as conn:
        add_signals(conn.cursor(), ana, [("location", "US-TX")], 10.0, 30)  # a strong learned topic
        cursor = conn.cursor(row_factory=dict_row)
        assert digest.user_digest_queries(cursor, SETTINGS, ana) == ["Nvidia", "Texas, United States"]
        assert digest.user_digest_queries(cursor, SETTINGS, bob) == ["Texas, United States"]
        assert digest.user_digest_queries(cursor, SETTINGS, cyd) == []
        one = Settings(_env_file=None, DIGEST_MAX_QUERIES=1)
        assert digest.user_digest_queries(cursor, one, ana) == ["Nvidia"]  # a follow is never pushed out


def test_delivery_never_repeats(app_db, world):
    user(app_db, "ana", "ana@x.com", follows_nvidia=True)
    mailer = FakeMailer()
    assert deliver(app_db, mailer) == {"users": 1, "emails": 1, "failed": 0}
    deliver(app_db, mailer)  # same day re-run
    with app_db.connect() as conn:  # the story is updated after it was sent
        conn.execute("UPDATE events SET last_updated = now() WHERE id = %s", (world["chips"],))
    deliver(app_db, mailer)
    assert len(mailer.sent) == 1 and "Chips" in mailer.sent[0][2]


def test_users_without_email_or_topics_get_nothing(app_db, world):
    user(app_db, "ana", follows_nvidia=True)  # no email
    user(app_db, "bob", "bob@x.com")  # no topics
    mailer = FakeMailer()
    assert deliver(app_db, mailer) == {"users": 1, "emails": 0, "failed": 0}
    assert mailer.sent == []


def test_failure_for_one_user_does_not_stop_others_and_is_retried(app_db, world):
    user(app_db, "ana", "ana@x.com", follows_nvidia=True)
    user(app_db, "bob", "bob@x.com", follows_nvidia=True)
    assert deliver(app_db, FakeMailer(fail_for={"ana@x.com"})) == {"users": 2, "emails": 1, "failed": 1}
    retry = FakeMailer()
    deliver(app_db, retry)
    assert [to for to, _, _ in retry.sent] == ["ana@x.com"]  # the failed claim was released


def test_claims_lease(app_db, world):
    uid = user(app_db, "ana", "ana@x.com", follows_nvidia=True)
    with app_db.connect() as conn:
        conn.execute("INSERT INTO event_deliveries (user_id, event_id, channel, status) VALUES (%s, %s, 'email', "
                     "'claimed')", (uid, world["chips"]))
    mailer = FakeMailer()
    deliver(app_db, mailer)
    assert mailer.sent == []  # an active claim: another sender may be at work
    with app_db.connect() as conn:
        conn.execute("UPDATE event_deliveries SET claimed_at = now() - interval '1 hour'")
    deliver(app_db, mailer)
    assert len(mailer.sent) == 1  # an expired claim is retried


@pytest.fixture
def api(app_db, monkeypatch):
    mailer = FakeMailer()
    settings = SETTINGS
    app = FastAPI()
    app.include_router(api_router)
    app.state.db = DirectDatabase()
    def build(request, tasks):
        if any("Texas" in q for q in request.query_list):
            raise RuntimeError("search down")
        return BuildResult(events=[], failed_events=[])

    runner = JobRunner(JobStore(app.state.db), build, LOG)
    runner.on_finished.append(digest.digest_job_followup(app.state.db, settings, lambda: mailer, LOG))
    app.state.jobs = runner
    app.dependency_overrides[get_settings] = lambda: settings
    with TestClient(app) as client:
        yield client, mailer
    runner.shutdown()


def wait_done(client, digest_id, headers):
    for _ in range(250):
        body = client.get(f"/v1/digests/{digest_id}", headers=headers).json()
        if body["status"] != "running":
            return body
        time.sleep(0.02)
    raise AssertionError("digest did not finish")


def test_digest_route_runs_one_build_per_user_then_delivers(api, app_db, world):
    client, mailer = api
    user(app_db, "ana", "ana@x.com", follows_nvidia=True)
    user(app_db, "bob", "bob@x.com", follows_nvidia=True)  # same topics as ana: shares her build
    user(app_db, "cyd", "cyd@x.com", learned_texas=True)  # its build fails
    h = {"Authorization": "Bearer secret-token"}
    assert client.post("/v1/digests:run").status_code == 401
    assert client.post("/v1/digests:run", headers={"Authorization": "Bearer nope"}).status_code == 401
    started = client.post("/v1/digests:run", headers=h)
    assert started.status_code == 202
    done = wait_done(client, started.json()["digest_id"], h)
    assert (done["status"], done["build_status"], done["delivery_status"]) == ("failed", "partial", "succeeded")
    assert (done["users_count"], done["emails_sent"]) == (3, 2)
    builds = {b["queries"][0]: b for b in done["builds"]}
    assert set(builds) == {"Nvidia", "Texas, United States"}
    assert len({b["job_id"] for b in done["builds"]}) == 2  # ana and bob share one job
    assert builds["Texas, United States"]["build_status"] == "failed"
    assert sorted(to for to, _, _ in mailer.sent) == ["ana@x.com", "bob@x.com"]


def test_repeated_post_reuses_the_active_run(api, app_db, world):
    client, _ = api
    with app_db.connect() as conn:
        active = conn.execute("INSERT INTO digest_runs DEFAULT VALUES RETURNING id").fetchone()[0]
    body = client.post("/v1/digests:run", headers={"Authorization": "Bearer secret-token"}).json()
    assert body["digest_id"] == str(active)


def test_no_topics_skips_the_build(api, app_db):
    client, _ = api
    body = client.post("/v1/digests:run", headers={"Authorization": "Bearer secret-token"}).json()
    assert body["builds"] == [] and body["status"] == "succeeded" and body["build_status"] == "skipped"


def test_digest_routes_need_the_token_setting(app_db):
    app = FastAPI()
    app.include_router(api_router)
    app.state.db = DirectDatabase()
    app.dependency_overrides[get_settings] = lambda: Settings(_env_file=None)
    with TestClient(app) as client:
        assert client.post("/v1/digests:run", headers={"Authorization": "Bearer x"}).status_code == 503


def test_runs_left_active_by_a_restart_are_closed(app_db):
    with app_db.connect() as conn:
        building = conn.execute("INSERT INTO digest_runs DEFAULT VALUES RETURNING id").fetchone()[0]
        uid = conn.execute("INSERT INTO users (username) VALUES ('ana') RETURNING id").fetchone()[0]
        conn.execute("INSERT INTO digest_run_users (run_id, user_id) VALUES (%s, %s)", (building, uid))
    assert digest.recover_digest_runs(DirectDatabase()) == 1
    with app_db.connect() as conn:
        assert conn.execute("SELECT build_status FROM digest_run_users").fetchone()[0] == "failed"
    run = digest.get_run(DirectDatabase(), building)
    assert (run["build_status"], run["delivery_status"]) == ("failed", "skipped") and "interrupted" in run["error"]
    with app_db.connect() as conn:
        conn.execute("INSERT INTO digest_runs (build_status, delivery_status) VALUES ('succeeded', 'running')")
    digest.recover_digest_runs(DirectDatabase())
    with app_db.connect() as conn:  # nothing is active any more, so a new run can start
        assert conn.execute("SELECT count(*) FROM digest_runs WHERE build_status = 'running' "
                            "OR delivery_status IN ('pending', 'running')").fetchone()[0] == 0


def test_a_user_build_deduped_onto_a_non_digest_job_still_finishes(app_db, world):
    ana = user(app_db, "ana", "ana@x.com", follows_nvidia=True)
    with app_db.connect() as conn:
        job = conn.execute("INSERT INTO build_jobs (request, request_hash, status, source) VALUES ('{}', 'h', "
                           "'succeeded', 'api') RETURNING id").fetchone()[0]
        run = conn.execute("INSERT INTO digest_runs (users_count) VALUES (1) RETURNING id").fetchone()[0]
        conn.execute("INSERT INTO digest_run_users (run_id, user_id, job_id) VALUES (%s, %s, %s)", (run, ana, job))
    mailer = FakeMailer()
    digest.digest_job_followup(DirectDatabase(), SETTINGS, lambda: mailer, LOG)(
        {"id": job, "status": "succeeded", "source": "api"})
    assert digest.run_status(digest.get_run(DirectDatabase(), run)) == "succeeded" and len(mailer.sent) == 1
