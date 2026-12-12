"""Phase 5: build jobs are stored, deduplicated, recovered after a restart, and judged only after success."""

import threading
import time
from datetime import UTC, datetime
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.v1 import api_router
from app.core.jobs import RESTART_ERROR, JobRunner, JobStore
from app.core.pipeline import BuildResult
from app.db.connect_db import DirectDatabase
from app.domain import Event
from app.packages import get_logger
from app.schemas import EventRequest

pytestmark = pytest.mark.db

REQUEST = EventRequest(query_list=["central bank interest rates"], time_range="pd", language="en")
T0, T1 = datetime(2026, 12, 10, 8, tzinfo=UTC), datetime(2026, 12, 10, 9, tzinfo=UTC)


def an_event(title="Rate decision"):
    return Event(id=uuid4(), title=title, summary="s", published_at_range_start=T0, published_at_range_end=T1,
                 importance_score=0.7)


def wait_for(predicate, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.02)
    raise AssertionError("timed out")


def status(store, job_id):
    return store.get(job_id)["status"]


def test_duplicate_submits_share_the_active_job(app_db):
    store = JobStore(DirectDatabase())
    job, created = store.submit(REQUEST)
    again, created_again = store.submit(EventRequest(**REQUEST.model_dump()))
    assert created and not created_again and again["id"] == job["id"]
    other, created_other = store.submit(EventRequest(query_list=["elections"]))
    assert created_other and other["id"] != job["id"]

    store.fail(job["id"], "boom")  # finished: the same request starts a new job
    new, created_new = store.submit(REQUEST)
    assert created_new and new["id"] != job["id"]


def test_restart_marks_unfinished_jobs_failed_and_cleanup_removes_old_ones(app_db):
    store = JobStore(DirectDatabase())
    queued, _ = store.submit(REQUEST)
    running, _ = store.submit(EventRequest(query_list=["x"]))
    store.start(running["id"])
    done, _ = store.submit(EventRequest(query_list=["y"]))
    store.succeed(done["id"], {"events": []}, [])

    assert store.recover() == 2
    for job in (queued, running):
        row = store.get(job["id"])
        assert row["status"] == "failed" and row["error"] == RESTART_ERROR and row["finished_at"]
    assert status(store, done["id"]) == "succeeded"

    with app_db.connect() as conn:
        conn.execute("UPDATE build_jobs SET finished_at = now() - interval '40 days' WHERE id = %s", (done["id"],))
    assert store.cleanup(30) == 1 and store.get(done["id"]) is None and store.get(queued["id"])


def test_job_succeeds_with_result_and_judgers_run_only_afterwards(app_db):
    store = JobStore(DirectDatabase())
    seen_by_judger = []
    judged = threading.Event()

    def judger(job_ref):
        seen_by_judger.append(status(store, job_ref["id"]))
        judged.set()

    job_ref = {}

    def build(request, judger_tasks):
        judger_tasks.add_task(judger, job_ref)
        return BuildResult(events=[an_event()], failed_events=[{"title": "Lost event", "error": "ValueError: x"}])

    runner = JobRunner(store, build, get_logger("test_jobs"))
    job, _ = runner.submit(REQUEST)
    job_ref["id"] = job["id"]
    assert judged.wait(5)
    assert seen_by_judger == ["succeeded"]  # the result was stored before any judger ran
    row = store.get(job["id"])
    assert row["result"]["events"][0]["title"] == "Rate decision"
    assert row["failed_events"] == [{"title": "Lost event", "error": "ValueError: x"}]
    runner.shutdown()


def test_failed_build_and_unstorable_result_fail_the_job(app_db, monkeypatch):
    store = JobStore(DirectDatabase())
    judged = []

    def failing_build(request, judger_tasks):
        judger_tasks.add_task(judged.append, "judged")
        raise RuntimeError("search is down")

    runner = JobRunner(store, failing_build, get_logger("test_jobs"))
    job, _ = runner.submit(REQUEST)
    wait_for(lambda: status(store, job["id"]) == "failed")
    assert store.get(job["id"])["error"] == "RuntimeError: search is down"

    def unstorable(*args):
        raise RuntimeError("disk full")

    runner.build = lambda request, judger_tasks: BuildResult(events=[an_event()], failed_events=[])
    monkeypatch.setattr(store, "succeed", unstorable)
    job, _ = runner.submit(EventRequest(query_list=["other"]))
    wait_for(lambda: status(store, job["id"]) == "failed")
    assert "the result could not be stored" in store.get(job["id"])["error"]
    assert judged == []  # no judgers for a job that did not succeed
    runner.shutdown()


@pytest.fixture
def client(app_db):
    release = threading.Event()

    def build(request, judger_tasks):
        release.wait(5)
        return BuildResult(events=[an_event()], failed_events=[])

    app = FastAPI()
    app.include_router(api_router)
    app.state.db = DirectDatabase()
    app.state.jobs = JobRunner(JobStore(app.state.db), build, get_logger("test_jobs"))
    with TestClient(app) as c:
        yield c, release
    app.state.jobs.shutdown()


def test_job_api_submit_poll_and_duplicate(client):
    c, release = client
    body = REQUEST.model_dump()
    assert c.post("/v1/jobs", json=body).status_code == 401  # a paid build needs a session
    assert c.post("/v1/jobs", json=body, headers={"Authorization": "Bearer nope"}).status_code == 401
    signed_up = c.post("/v1/auth/signup", json={"username": "runner", "password": "password-123"}).json()
    h = {"Authorization": f"Bearer {signed_up['token']}"}
    first = c.post("/v1/jobs", json=body, headers=h)
    assert first.status_code == 202 and first.json()["status"] == "queued"
    job_id = first.json()["job_id"]
    duplicate = c.post("/v1/jobs", json=body, headers=h)
    assert duplicate.status_code == 200 and duplicate.json()["job_id"] == job_id
    assert str(c.app.state.jobs.store.get(job_id)["user_id"]) == signed_up["user"]["id"]  # audit
    assert "user_id" not in c.get(f"/v1/jobs/{job_id}").json()  # reading stays open and shows no owner

    release.set()
    wait_for(lambda: c.get(f"/v1/jobs/{job_id}").json()["status"] == "succeeded")
    job = c.get(f"/v1/jobs/{job_id}").json()
    assert job["request"] == body and job["failed_events"] == [] and job["error"] is None
    assert job["result"]["events"][0]["title"] == "Rate decision"
    assert c.get(f"/v1/jobs/{uuid4()}").status_code == 404
    assert c.post("/v1/jobs", json={"query_list": []}, headers=h).status_code == 422


def test_list_events_returns_stored_events_newest_first(client, app_db):
    c, _ = client
    with app_db.connect() as conn:
        def event(title, end):
            return conn.execute("""INSERT INTO events (title, summary, importance_score, published_at_range_start,
                                   published_at_range_end) VALUES (%s, 's', 0.5, %s, %s) RETURNING id""",
                                (title, T0, end)).fetchone()[0]
        event("Old event", T0)
        new = event("New event", T1)
        conn.execute("INSERT INTO events (title) VALUES ('Unsummarized')")
        article = conn.execute("INSERT INTO articles (title, link) VALUES ('A', 'https://a.test') RETURNING id").fetchone()[0]
        conn.execute("INSERT INTO event_article_relationships VALUES (%s, %s)", (new, article))
        keyword = conn.execute("INSERT INTO keywords (label) VALUES ('Economy') RETURNING id").fetchone()[0]
        conn.execute("INSERT INTO event_keyword_relationships (event_id, keyword_id, relevance_score) "
                     "VALUES (%s, %s, 0.9)", (new, keyword))

    events = c.get("/v1/events").json()["events"]
    assert [e["title"] for e in events] == ["New event", "Old event"]
    assert events[0]["articles"][0]["link"] == "https://a.test"
    assert events[0]["keywords"] == [{"label": "Economy", "path": ["Economy"]}]
    assert [e["title"] for e in c.get("/v1/events", params={"since": "2026-12-10T08:30:00Z"}).json()["events"]] \
        == ["New event"]
    assert len(c.get("/v1/events", params={"limit": 1}).json()["events"]) == 1


def test_source_conversation_and_recent_counts(app_db):
    store = JobStore(DirectDatabase())
    with app_db.connect() as conn:
        uid = conn.execute("INSERT INTO users (username) VALUES ('ana') RETURNING id").fetchone()[0]
        other = conn.execute("INSERT INTO users (username) VALUES ('bob') RETURNING id").fetchone()[0]
        conv = conn.execute("INSERT INTO chat_conversations (user_id) VALUES (%s) RETURNING id", (uid,)).fetchone()[0]
    job, _ = store.submit(REQUEST, uid, source="chat", conversation_id=conv)
    assert (job["source"], job["conversation_id"]) == ("chat", conv)
    store.submit(EventRequest(query_list=["b"]), uid)  # source api
    store.submit(EventRequest(query_list=["c"]), other, source="chat")
    assert store.count_recent(uid, "chat", 24) == 1
    with app_db.connect() as conn:
        conn.execute("UPDATE build_jobs SET created_at = now() - interval '25 hours' WHERE id = %s", (job["id"],))
    assert store.count_recent(uid, "chat", 24) == 0


def test_on_finished_callbacks_run_and_cannot_change_the_status(app_db):
    store = JobStore(DirectDatabase())
    seen = []

    def boom(job):
        raise RuntimeError("callback bug")

    runner = JobRunner(store, lambda request, tasks: BuildResult(events=[an_event()], failed_events=[]),
                       get_logger("test_jobs"))
    runner.on_finished += [boom, lambda job: seen.append((job["id"], job["status"]))]
    job, _ = runner.submit(REQUEST)
    wait_for(lambda: seen)
    assert seen == [(job["id"], "succeeded")] and status(store, job["id"]) == "succeeded"
    runner.shutdown()
