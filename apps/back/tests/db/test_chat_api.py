"""The chat API: turns with tools, citations, live builds with a daily limit and the follow-up reply."""

import json
import re
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.deps import get_settings
from app.api.v1 import api_router
from app.chat import agent as chat_agent
from app.core.config import Settings
from app.core.jobs import JobRunner, JobStore
from app.core.pipeline import BuildResult
from app.db.connect_db import DirectDatabase
from app.packages import get_logger
from tests.chat_fakes import scripted
from tests.db.test_chat_tools import stored  # noqa: F401  (fixture)
from tests.db.test_interests import WordEmbeddings

pytestmark = pytest.mark.db
UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-")


@pytest.fixture
def judged(monkeypatch):
    calls = []
    monkeypatch.setattr(chat_agent, "score_agent_output", lambda **kw: calls.append(kw))
    return calls


@pytest.fixture
def chat(app_db, monkeypatch, judged):
    """(client, make_model, runner). make_model(*steps) installs a scripted model for the next turns."""
    builds = {"fail": False}

    def build(request, tasks):
        if builds["fail"]:
            raise RuntimeError("search API down")
        return BuildResult(events=[], failed_events=[])

    monkeypatch.setattr(chat_agent, "extract_and_record", lambda *a, **kw: [])  # no real extraction call
    settings = Settings(_env_file=None, CHAT_BUILDS_PER_USER_PER_DAY=1, DEEPSEEK_API_KEY="k")
    app = FastAPI()
    app.include_router(api_router)
    app.state.db = DirectDatabase()
    app.state.embedding_model = WordEmbeddings()
    runner = JobRunner(JobStore(app.state.db), build, get_logger("test_chat"))
    runner.on_finished.append(chat_agent.chat_job_followup(app.state.db, settings, app.state.embedding_model,
                                                           runner, get_logger("test_chat")))
    app.state.jobs = runner
    app.dependency_overrides[get_settings] = lambda: settings
    models = []

    def make_model(*steps):
        model = scripted(*steps)
        models.append(model)
        monkeypatch.setattr(chat_agent, "get_llm_client", lambda **kw: model)
        return model

    with TestClient(app) as client:
        yield client, make_model, runner, builds
    runner.shutdown()


def login(client):
    body = client.post("/v1/auth/signup", json={"username": "zoe", "password": "password-123"}).json()
    uid, h = body["user"]["id"], {"Authorization": f"Bearer {body['token']}"}
    cid = client.post(f"/v1/users/{uid}/conversations", json={}, headers=h).json()["id"]
    return uid, h, cid


def say(client, uid, h, cid, text):
    return client.post(f"/v1/users/{uid}/conversations/{cid}/messages", json={"content": text}, headers=h)


def test_turn_searches_and_cites(chat, stored, judged):  # noqa: F811
    client, make_model, _, _ = chat
    uid, h, cid = login(client)
    model = make_model(("search_events", {"query": "nvidia chips"}), "Nvidia's chips event: E_1.")
    r = say(client, uid, h, cid, "nvidia news?")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["message"]["content"] == "Nvidia's chips event: E_1."
    assert [e["title"] for e in body["cited_events"]] == ["CA chips"] and body["pending_job"] is None
    seen = json.dumps([[m.content for m in msgs] for msgs in model.received])
    assert "CA chips" in seen and not UUID_RE.search(seen)  # hard constraint: no ids reach the model
    assert len(judged) == 1  # queued in background tasks (TestClient runs them after the response)
    convo = client.get(f"/v1/users/{uid}/conversations/{cid}", headers=h).json()
    assert [m["role"] for m in convo["messages"]] == ["user", "assistant"]
    assert [e["ref"] for e in convo["cited_events"]] == ["E_1"]  # for replies that arrive by polling


def test_invented_ref_is_dropped(chat, stored):  # noqa: F811
    client, make_model, _, _ = chat
    uid, h, cid = login(client)
    make_model("See E_99.")
    assert say(client, uid, h, cid, "hi").json()["cited_events"] == []


def test_history_is_sent_on_the_next_turn(chat, stored):  # noqa: F811
    client, make_model, _, _ = chat
    uid, h, cid = login(client)
    make_model("first answer")
    say(client, uid, h, cid, "first question")
    model = make_model("second answer")
    say(client, uid, h, cid, "second question")
    assert [m.content for m in model.received[0][-3:]] == ["first question", "first answer", "second question"]


def test_live_build_limit_and_follow_up(chat, stored, app_db):  # noqa: F811
    client, make_model, runner, _ = chat
    uid, h, cid = login(client)
    make_model(("start_news_search", {"queries": ["tsmc arizona"]}), "Searching (J_1), about 2 minutes.",
               "J_1 finished; nothing new about TSMC yet.")
    first = say(client, uid, h, cid, "tsmc arizona?").json()
    runner.jobs.shutdown(wait=True)
    runner.followups.shutdown(wait=True)
    convo = client.get(f"/v1/users/{uid}/conversations/{cid}", headers=h).json()
    assert first["pending_job"] is None or first["pending_job"]["status"] in ("queued", "running")
    assert convo["pending_job"] is None
    assert convo["messages"][-1] == {**convo["messages"][-1], "role": "assistant",
                                     "content": "J_1 finished; nothing new about TSMC yet."}
    model = make_model(("start_news_search", {"queries": ["tsmc again"]}), "Limit reached.")
    say(client, uid, h, cid, "search again")
    tool_results = [m.content for m in model.received[-1] if m.type == "tool"]
    assert "daily limit" in tool_results[-1]


def test_failed_build_leaves_a_note(chat, stored):  # noqa: F811
    client, make_model, runner, builds = chat
    builds["fail"] = True
    uid, h, cid = login(client)
    make_model(("start_news_search", {"queries": ["x"]}), "Searching.", "The search failed; try again later.")
    say(client, uid, h, cid, "x?")
    runner.jobs.shutdown(wait=True)
    runner.followups.shutdown(wait=True)
    convo = client.get(f"/v1/users/{uid}/conversations/{cid}", headers=h).json()
    assert convo["pending_job"] is None and convo["messages"][-1]["content"] == "The search failed; try again later."


def test_conversations_are_private(chat, stored):  # noqa: F811
    client, make_model, _, _ = chat
    uid, h, cid = login(client)
    other = client.post("/v1/auth/signup", json={"username": "yan", "password": "password-123"}).json()
    oh = {"Authorization": f"Bearer {other['token']}"}
    oid = other["user"]["id"]
    assert client.get(f"/v1/users/{oid}/conversations/{cid}", headers=oh).status_code == 404
    assert client.get(f"/v1/users/{uid}/conversations/{cid}", headers=oh).status_code == 403
    assert client.get(f"/v1/users/{uid}/conversations/{uuid4()}", headers=h).status_code == 404
    assert [c["id"] for c in client.get(f"/v1/users/{uid}/conversations", headers=h).json()] == [cid]
    assert client.delete(f"/v1/users/{uid}/conversations/{cid}", headers=h).status_code == 204
    assert client.delete(f"/v1/users/{uid}/conversations/{cid}", headers=h).status_code == 404
