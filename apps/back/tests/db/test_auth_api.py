"""Sign up, log in, sessions, ownership of /v1/users routes, the failed-login limiter, and login on paid builds."""

import base64
import threading
import time
from datetime import UTC, datetime, timedelta

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.deps import get_settings
from app.api.v1 import api_router
from app.core import security
from app.core.config import Settings
from app.core.jobs import JobRunner, JobStore
from app.core.pipeline import BuildResult
from app.db.connect_db import DirectDatabase
from app.packages import get_logger

pytestmark = pytest.mark.db

PASSWORD = "password-123"


def make_client(**overrides) -> TestClient:
    app = FastAPI()
    app.include_router(api_router)
    app.state.db = DirectDatabase()
    app.state.release = threading.Event()

    def build(request, judger_tasks):
        app.state.release.wait(5)
        return BuildResult(events=[], failed_events=[])

    app.state.jobs = JobRunner(JobStore(app.state.db), build, get_logger("test_auth"))
    app.dependency_overrides[get_settings] = lambda: Settings(_env_file=None, **overrides)
    return TestClient(app)


@pytest.fixture
def api(app_db):
    with make_client() as c:
        yield c
    c.app.state.jobs.shutdown()


def signup(api, name="ana", password=PASSWORD, **profile):
    response = api.post("/v1/auth/signup", json={"username": name, "password": password, **profile})
    assert response.status_code == 201, response.text
    return response.json()


def auth(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


def login(api, name="ana", password=PASSWORD):
    return api.post("/v1/auth/login", json={"username": name, "password": password})


def test_signup_logs_in_and_hides_the_hash(api, app_db):
    body = signup(api, " Ana ", user_language="en")
    assert body["user"]["username"] == "ana"  # normalized
    assert set(body["user"]) == {"id", "username", "country_code", "user_language", "created_at", "email",
                                 "onboarded_at"}
    expires = datetime.fromisoformat(body["expires_at"])
    assert timedelta(days=29, hours=23) < expires - datetime.now(UTC) <= timedelta(days=30)
    assert api.get("/v1/auth/me", headers=auth(body["token"])).json() == body["user"]
    with app_db.connect() as conn:
        stored_hash, token_hash = conn.execute(
            "SELECT u.password_hash, s.token_hash FROM users u JOIN sessions s ON s.user_id = u.id").fetchone()
    assert stored_hash.startswith("scrypt$") and PASSWORD not in stored_hash
    assert bytes(token_hash) == security.token_hash(body["token"])  # only the hash is stored


@pytest.mark.parametrize("payload, status", [
    ({"username": "ab", "password": PASSWORD}, 422),  # too short
    ({"username": "ana b", "password": PASSWORD}, 422),
    ({"username": "Admin", "password": PASSWORD}, 422),  # reserved, any case
    ({"username": "anabel", "password": "short"}, 422),
    ({"username": "anabel", "password": "x" * 129}, 422),
])
def test_signup_validation(api, payload, status):
    assert api.post("/v1/auth/signup", json=payload).status_code == status


def test_taken_names_conflict_and_legacy_accounts_are_not_taken_over(api, app_db):
    signup(api, "ana")
    assert api.post("/v1/auth/signup", json={"username": "ANA", "password": PASSWORD}).status_code == 409
    with app_db.connect() as conn:  # a user from before passwords existed, with a subscription
        legacy = conn.execute("INSERT INTO users (username) VALUES ('Legacy') RETURNING id").fetchone()[0]
        conn.execute("INSERT INTO locations (code, name, kind, country_code) VALUES ('US', 'US', 'country', 'US')")
        conn.execute("INSERT INTO user_locations (user_id, location_code) VALUES (%s, 'US')", (legacy,))
    assert api.post("/v1/auth/signup", json={"username": "legacy", "password": PASSWORD}).status_code == 409
    unknown, no_password = login(api, "nobody", PASSWORD), login(api, "legacy", PASSWORD)
    assert unknown.status_code == no_password.status_code == 401
    assert unknown.json() == no_password.json() == {"detail": "invalid username or password"}
    with app_db.connect() as conn:
        row = conn.execute("SELECT username, password_hash, (SELECT count(*) FROM user_locations "
                           "WHERE user_id = %s) FROM users WHERE id = %s", (legacy, legacy)).fetchone()
    assert row == ("Legacy", None, 1)  # untouched


def test_login_wrong_password_and_case_insensitive_name(api):
    signup(api, "ana")
    wrong = login(api, "ana", "wrong-password")
    assert wrong.status_code == 401 and wrong.json() == {"detail": "invalid username or password"}
    assert wrong.headers["www-authenticate"] == "Bearer"
    ok = login(api, " ANA ")
    assert ok.status_code == 200 and ok.json()["user"]["username"] == "ana"


def test_missing_bad_expired_and_revoked_tokens_are_401(api, app_db):
    token = signup(api)["token"]
    assert api.get("/v1/auth/me").status_code == 401
    assert api.get("/v1/auth/me", headers=auth("not-a-token")).status_code == 401
    assert api.get("/v1/auth/me", headers={"Authorization": f"Basic {token}"}).status_code == 401
    digest = security.token_hash(token)
    with app_db.connect() as conn:
        conn.execute("UPDATE sessions SET expires_at = now() + interval '1 minute' WHERE token_hash = %s", (digest,))
    assert api.get("/v1/auth/me", headers=auth(token)).status_code == 200  # just inside the boundary
    with app_db.connect() as conn:
        conn.execute("UPDATE sessions SET expires_at = now() - interval '1 millisecond' WHERE token_hash = %s",
                     (digest,))
    assert api.get("/v1/auth/me", headers=auth(token)).status_code == 401
    other = login(api).json()["token"]
    with app_db.connect() as conn:
        conn.execute("UPDATE sessions SET revoked_at = now() WHERE token_hash = %s", (security.token_hash(other),))
    assert api.get("/v1/auth/me", headers=auth(other)).status_code == 401


def test_expiry_is_fixed_despite_activity(api, app_db):
    token = signup(api)["token"]
    digest = security.token_hash(token)

    def session_times():
        with app_db.connect() as conn:
            return conn.execute("SELECT expires_at, last_used_at FROM sessions WHERE token_hash = %s",
                                (digest,)).fetchone()

    expires_before, used_before = session_times()
    assert used_before is None
    for _ in range(3):
        assert api.get("/v1/auth/me", headers=auth(token)).status_code == 200
    expires_after, used_after = session_times()
    assert expires_after == expires_before and used_after is not None


def test_session_ttl_setting(app_db):
    with make_client(SESSION_TTL_DAYS=2) as c:
        expires = datetime.fromisoformat(signup(c)["expires_at"])
    c.app.state.jobs.shutdown()
    assert expires - datetime.now(UTC) <= timedelta(days=2)


def test_a_token_only_reaches_its_own_user(api):
    ana, bob = signup(api, "ana"), signup(api, "bob")
    bob_id = bob["user"]["id"]
    h = auth(ana["token"])
    assert api.get(f"/v1/users/{bob_id}", headers=h).status_code == 403
    assert api.patch(f"/v1/users/{bob_id}", json={"user_language": "fr"}, headers=h).status_code == 403
    assert api.get(f"/v1/users/{bob_id}/feed", headers=h).status_code == 403
    assert api.put(f"/v1/users/{bob_id}/password", json={"current_password": PASSWORD, "new_password": "x" * 9},
                   headers=h).status_code == 403
    assert api.delete(f"/v1/users/{bob_id}", headers=h).status_code == 403
    assert api.get(f"/v1/users/{bob_id}", headers=auth(bob["token"])).json()["username"] == "bob"


def test_logout_revokes_and_is_idempotent(api):
    token = signup(api)["token"]
    second = login(api).json()["token"]
    assert api.post("/v1/auth/logout", headers=auth(token)).status_code == 204
    assert api.get("/v1/auth/me", headers=auth(token)).status_code == 401
    assert api.post("/v1/auth/logout", headers=auth(token)).status_code == 204  # again: still fine
    assert api.post("/v1/auth/logout").status_code == 204  # no token at all
    assert api.get("/v1/auth/me", headers=auth(second)).status_code == 200  # other sessions unaffected


def test_password_change_revokes_other_sessions(api):
    body = signup(api)
    uid, current = body["user"]["id"], body["token"]
    other = login(api).json()["token"]
    path, h = f"/v1/users/{uid}/password", auth(current)
    assert api.put(path, json={"current_password": "wrong-password", "new_password": "new-password-1"},
                   headers=h).status_code == 403  # not 401: the session itself is fine
    assert api.put(path, json={"current_password": PASSWORD, "new_password": "short"}, headers=h).status_code == 422
    assert api.put(path, json={"current_password": PASSWORD, "new_password": "new-password-1"},
                   headers=h).status_code == 204
    assert api.get("/v1/auth/me", headers=auth(other)).status_code == 401
    assert api.get("/v1/auth/me", headers=h).status_code == 200  # the session that changed it stays
    assert login(api, "ana", PASSWORD).status_code == 401
    assert login(api, "ana", "new-password-1").status_code == 200


def test_delete_account_removes_its_sessions(api, app_db):
    body = signup(api)
    login(api)
    assert api.delete(f"/v1/users/{body['user']['id']}", headers=auth(body["token"])).status_code == 204
    with app_db.connect() as conn:
        assert conn.execute("SELECT count(*) FROM sessions").fetchone()[0] == 0
    assert login(api).status_code == 401
    assert signup(api)["user"]["id"] != body["user"]["id"]  # the name is free again, as a new account


def test_failed_logins_are_limited_per_account(app_db):
    with make_client(LOGIN_MAX_FAILURES_PER_ACCOUNT=3, LOGIN_MAX_FAILURES_PER_IP=100) as c:
        signup(c, "ana")
        signup(c, "bob")
        for _ in range(3):
            assert login(c, "ana", "wrong-password").status_code == 401
        blocked = login(c, "ana")  # even the right password waits
        assert blocked.status_code == 429 and int(blocked.headers["retry-after"]) > 0
        assert login(c, "ANA").status_code == 429  # same account, any case
        assert login(c, "bob").status_code == 200  # other accounts are not affected
    c.app.state.jobs.shutdown()


def test_failed_logins_are_limited_per_ip(app_db):
    with make_client(LOGIN_MAX_FAILURES_PER_ACCOUNT=100, LOGIN_MAX_FAILURES_PER_IP=3) as c:
        signup(c, "ana")  # signups count against the IP too
        assert login(c, "nobody1", "x" * 8).status_code == 401
        assert login(c, "nobody2", "x" * 8).status_code == 401
        assert login(c, "ana").status_code == 429
        assert c.post("/v1/auth/signup", json={"username": "carl", "password": PASSWORD}).status_code == 429
    c.app.state.jobs.shutdown()


def test_login_rehashes_weaker_parameters(api, app_db):
    uid = signup(api)["user"]["id"]
    salt = b"0123456789abcdef"
    weak_digest = security._scrypt(PASSWORD, salt, 1024, 8, 1, 32)
    weak = f"scrypt$1024$8$1${base64.b64encode(salt).decode()}${base64.b64encode(weak_digest).decode()}"
    with app_db.connect() as conn:
        conn.execute("UPDATE users SET password_hash = %s WHERE id = %s", (weak, uid))
    assert login(api).status_code == 200
    with app_db.connect() as conn:
        stored = conn.execute("SELECT password_hash FROM users WHERE id = %s", (uid,)).fetchone()[0]
    assert stored.startswith("scrypt$16384$") and security.verify_password(PASSWORD, stored)


def test_deleting_a_user_keeps_its_running_job_without_an_owner(api):
    body = signup(api)
    h = auth(body["token"])
    job_id = api.post("/v1/jobs", json={"query_list": ["rates"]}, headers=h).json()["job_id"]
    assert api.delete(f"/v1/users/{body['user']['id']}", headers=h).status_code == 204
    api.app.state.release.set()
    deadline = time.monotonic() + 10
    while api.get(f"/v1/jobs/{job_id}").json()["status"] != "succeeded":
        assert time.monotonic() < deadline
        time.sleep(0.05)
    assert api.app.state.jobs.store.get(job_id)["user_id"] is None


def test_reads_and_the_dag_endpoint_need_no_login(api):
    assert api.get("/v1/events").status_code == 200
    assert api.get("/v1/keywords").status_code == 200
    assert api.get("/v1/locations").status_code == 200

    paths = api.app.openapi()["paths"]  # a bearer-token dependency shows up as the operation's `security`
    assert "security" not in paths["/v1/events:build"]["post"]  # the Airflow DAG sends no token (hard constraint)
    assert "security" not in paths["/v1/jobs/{job_id}"]["get"]  # reading a job is not an ownership check
    # GET /v1/events and /v1/events/{id} accept an optional token (to record interest signals); still open:
    assert api.get("/v1/events", headers={"Authorization": "Bearer not-a-session"}).status_code == 200
    assert "security" in paths["/v1/jobs"]["post"] and "security" in paths["/v1/jobs:subscriptions"]["post"]
    assert all("security" in op for path, ops in paths.items() if path.startswith("/v1/users/") for op in ops.values())


def test_signup_email_is_optional_normalized_and_unique(api):
    assert signup(api, "ana", email=" Me@X.com ")["user"]["email"] == "me@x.com"
    assert signup(api, "bob")["user"]["email"] is None
    taken = api.post("/v1/auth/signup", json={"username": "cyd", "password": PASSWORD, "email": "me@X.COM"})
    assert taken.status_code == 409 and "email" in taken.json()["detail"]
    bad = api.post("/v1/auth/signup", json={"username": "dee", "password": PASSWORD, "email": "nope"})
    assert bad.status_code == 422
