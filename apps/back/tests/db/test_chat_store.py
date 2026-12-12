"""Chat storage: conversations, messages, pending chat builds and per-conversation refs."""

import pytest
from psycopg.rows import dict_row

from app.chat.refs import ConversationRefs
from app.db import chat as db_chat

pytestmark = pytest.mark.db


@pytest.fixture
def setup(app_db):
    with app_db.connect() as conn:
        users = [conn.execute("INSERT INTO users (username) VALUES (%s) RETURNING id", (n,)).fetchone()[0]
                 for n in ("ana", "bob")]
        event = conn.execute("INSERT INTO events (title) VALUES ('x') RETURNING id").fetchone()[0]
        cur = conn.cursor(row_factory=dict_row)
        conv_a = db_chat.create_conversation(cur, users[0], "first")["id"]
        conv_b = db_chat.create_conversation(cur, users[0], "second")["id"]
    return {"ana": users[0], "bob": users[1], "event": event, "a": conv_a, "b": conv_b}


def test_refs_are_stable_per_conversation(app_db, setup):
    with app_db.connect() as conn:
        a = ConversationRefs(conn.cursor(row_factory=dict_row), setup["a"])
        assert a.ref("event", setup["event"]) == "E_1" and a.ref("event", setup["event"]) == "E_1"
        assert a.ref("job", setup["event"]) == "J_1"  # numbering is per kind
    with app_db.connect() as conn:
        cur = conn.cursor(row_factory=dict_row)
        assert ConversationRefs(cur, setup["a"]).resolve("E_1") == ("event", setup["event"])
        assert ConversationRefs(cur, setup["b"]).resolve("E_1") is None
        assert ConversationRefs(cur, setup["a"]).resolve("E_99") is None


def test_conversations_belong_to_their_user(app_db, setup):
    with app_db.connect() as conn:
        cur = conn.cursor(row_factory=dict_row)
        assert db_chat.get_conversation(cur, setup["bob"], setup["a"]) is None
        assert db_chat.get_conversation(cur, setup["ana"], setup["a"])["title"] == "first"
        assert [c["title"] for c in db_chat.list_conversations(cur, setup["ana"])] == ["second", "first"]
        assert not db_chat.delete_conversation(cur, setup["bob"], setup["a"])
        assert db_chat.delete_conversation(cur, setup["ana"], setup["a"])


def test_recent_messages_start_at_a_user_message(app_db, setup):
    with app_db.connect() as conn:
        cur = conn.cursor(row_factory=dict_row)
        add = lambda role, content, **kw: db_chat.append_message(cur, setup["a"], role, content, **kw)  # noqa: E731
        add("user", "q1")
        add("assistant", "", tool_calls=[{"id": "c1", "name": "search_events", "args": {}}])
        add("tool", "{}", tool_call_id="c1")
        add("assistant", "a1")
        add("user", "q2")
        add("assistant", "a2")
        assert [m["content"] for m in db_chat.recent_messages(cur, setup["a"], 3)] == ["q2", "a2"]
        assert [m["content"] for m in db_chat.recent_messages(cur, setup["a"], 5)] == ["q2", "a2"]
        assert len(db_chat.recent_messages(cur, setup["a"], 6)) == 6


def test_pending_job_follows_the_job_status(app_db, setup):
    with app_db.connect() as conn:
        job = conn.execute("""INSERT INTO build_jobs (status, request, request_hash, user_id, source, conversation_id)
                              VALUES ('queued', '{}', 'h', %s, 'chat', %s) RETURNING id""",
                           (setup["ana"], setup["a"])).fetchone()[0]
        cur = conn.cursor(row_factory=dict_row)
        assert db_chat.pending_job(cur, setup["a"]) == {"job_id": job, "status": "queued"}
        assert db_chat.pending_job(cur, setup["b"]) is None
        conn.execute("UPDATE build_jobs SET status = 'failed' WHERE id = %s", (job,))
        assert db_chat.pending_job(cur, setup["a"]) is None
        assert db_chat.conversation_of_job(cur, job) == {"conversation_id": setup["a"], "user_id": setup["ana"]}


def test_deleting_the_user_removes_chats(app_db, setup):
    with app_db.connect() as conn:
        ConversationRefs(conn.cursor(row_factory=dict_row), setup["a"]).ref("event", setup["event"])
        db_chat.append_message(conn.cursor(row_factory=dict_row), setup["a"], "user", "hi")
        conn.execute("DELETE FROM users WHERE id = %s", (setup["ana"],))
        counts = [conn.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
                  for t in ("chat_conversations", "chat_messages", "chat_refs")]
    assert counts == [0, 0, 0]
