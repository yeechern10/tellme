"""Interests learned from chat messages, in the background."""

import logging

import pytest
from psycopg.rows import dict_row

from app.chat import agent as chat_agent
from app.chat.extract import extract_and_record
from app.core.config import Settings
from app.db.connect_db import DirectDatabase
from app.db.interests import learned_topics
from app.llm.outputs import ChatInterestResult
from tests.db.test_chat_api import chat, judged, login, say  # noqa: F401  (fixtures)
from tests.db.test_chat_tools import stored  # noqa: F401  (fixture)
from tests.db.test_interests import WordEmbeddings, world  # noqa: F401  (fixture)
from tests.pipeline.fakes import FakeLangfuse, FakeLLM

pytestmark = pytest.mark.db
SETTINGS = Settings(_env_file=None, DEEPSEEK_API_KEY="k")


@pytest.fixture
def fake_llm(monkeypatch):
    llm = FakeLLM()
    monkeypatch.setattr("app.llm.agent_runner.get_llm_client", llm.client)
    monkeypatch.setattr("app.llm.agent_runner.get_client", FakeLangfuse())
    monkeypatch.setattr("app.llm.agent_runner.score_agent_output", lambda **kw: None)
    return llm


@pytest.fixture
def user(app_db):
    with app_db.connect() as conn:
        return conn.execute("INSERT INTO users (username) VALUES ('ana') RETURNING id").fetchone()[0]


def scores(app_db, uid):
    with app_db.connect() as conn:
        return {(r["topic_type"], r["label"]): round(r["score"], 2)
                for r in learned_topics(conn.cursor(row_factory=dict_row), uid, 30)}


def test_extraction_records_learned_topics(app_db, world, user, fake_llm):  # noqa: F811
    text = "what is co:Nvidia doing in loc:MY about topic:interest rates?"
    topics = extract_and_record(DirectDatabase(), SETTINGS, WordEmbeddings(), user, text, None,
                                logging.getLogger("t"))
    assert {t[0] for t in topics} == {"company", "location", "keyword"}
    assert scores(app_db, user) == {("company", "Nvidia"): 1.0, ("location", "Malaysia"): 1.0,
                                    ("keyword", "interest rates"): 1.0}
    [call] = fake_llm.calls_for(ChatInterestResult)
    assert "co:Nvidia" in call.user_text


def test_unknown_values_are_skipped_without_error(app_db, world, user, fake_llm):  # noqa: F811
    extract_and_record(DirectDatabase(), SETTINGS, WordEmbeddings(), user, "loc:ZZ topic:volcanoes", None,
                       logging.getLogger("t"))
    assert scores(app_db, user) == {}


def test_turn_queues_extraction_after_the_reply(chat, stored, monkeypatch):  # noqa: F811
    client, make_model, _, _ = chat
    calls = []

    def boom(*args, **kwargs):
        calls.append(args)
        raise RuntimeError("extraction bug")

    monkeypatch.setattr(chat_agent, "extract_and_record", boom)
    uid, h, cid = login(client)
    make_model("first")
    say(client, uid, h, cid, "hello")
    make_model("second")
    r = say(client, uid, h, cid, "tell me about co:Nvidia")
    assert r.status_code == 200  # an extraction failure never reaches the user
    assert [c[4:6] for c in calls] == [("hello", None), ("tell me about co:Nvidia", "first")]
