"""Chat tools: refs only in what the model sees, errors instead of exceptions, follows and imports."""

import json
import logging
import re

import pytest
from psycopg.rows import dict_row

from app.chat.tools import ChatContext, make_tools
from app.core.config import Settings
from app.db import chat as db_chat
from app.db.connect_db import DirectDatabase
from app.db.init_locations_table import sync_locations
from tests.db.test_interests import LOCATIONS, WordEmbeddings, word_vector

pytestmark = pytest.mark.db
UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-")


@pytest.fixture
def stored(app_db):
    with app_db.connect() as conn:
        sync_locations(conn, LOCATIONS)
        user = conn.execute("INSERT INTO users (username) VALUES ('ana') RETURNING id").fetchone()[0]
        nvidia = conn.execute("INSERT INTO companies (name, normalized_name) VALUES ('Nvidia', 'nvidia') "
                              "RETURNING id").fetchone()[0]
        conn.execute("INSERT INTO keywords (source_id, label, embedding) VALUES ('medtop:04', 'economy', %s::vector)",
                     (word_vector("economy"),))

        def event(title, text, importance=0.5):
            return conn.execute(
                "INSERT INTO events (title, summary, importance_score, published_at_range_start, "
                "published_at_range_end, embedding) VALUES (%s, %s, %s, now(), now(), %s::vector) RETURNING id",
                (title, f"summary of {title}", importance, word_vector(text))).fetchone()[0]

        chips, storm = event("CA chips", "nvidia chips"), event("TX storm", "texas storm")
        conn.execute("INSERT INTO event_companies (event_id, company_id) VALUES (%s, %s)", (chips, nvidia))
        conn.execute("INSERT INTO event_locations (event_id, location_code) VALUES (%s, 'US-CA')", (chips,))
        article = conn.execute(
            "INSERT INTO articles (title, link, snippet, source, published_at, embedding) VALUES "
            "('Nvidia beats', 'https://x.test/n', 'snip', 'X', now(), %s::vector) RETURNING id",
            (word_vector("nvidia chips"),)).fetchone()[0]
        conn.execute("INSERT INTO event_article_relationships (event_id, article_id) VALUES (%s, %s)",
                     (chips, article))
        conv = db_chat.create_conversation(conn.cursor(row_factory=dict_row), user, "c")["id"]
        other = db_chat.create_conversation(conn.cursor(row_factory=dict_row), user, "other")["id"]
    return {"user": user, "conv": conv, "other": other, "chips": chips, "storm": storm}


def make_ctx(stored, conversation=None):
    return ChatContext(db=DirectDatabase(), user_id=stored["user"], conversation_id=conversation or stored["conv"],
                       settings=Settings(_env_file=None), embedding_model=WordEmbeddings(), jobs=None,
                       logger=logging.getLogger("test"))


def call(ctx, tool_name, **args):
    tool = next(t for t in make_tools(ctx) if t.name == tool_name)
    return json.loads(tool.invoke(args))


def test_tool_names(stored):
    assert {t.name for t in make_tools(make_ctx(stored))} == {
        "search_events", "get_event", "search_articles", "follow", "unfollow", "start_news_search",
        "import_interests"}


def test_search_events_returns_refs_only(stored):
    ctx = make_ctx(stored)
    out = call(ctx, "search_events", query="nvidia chips")
    assert [e["title"] for e in out["events"]] == ["CA chips", "TX storm"]
    first = out["events"][0]
    assert first["ref"] == "E_1" and first["companies"] == ["Nvidia"] and first["locations"] == ["California"]
    assert not UUID_RE.search(json.dumps(out))
    assert ctx.cited == ["E_1", "E_2"]


def test_search_events_filters_and_limit(stored):
    ctx = make_ctx(stored)
    assert [e["title"] for e in call(ctx, "search_events", query="storm", company="Nvidia")["events"]] == ["CA chips"]
    assert [e["title"] for e in call(ctx, "search_events", query="storm", location="US")["events"]] == ["CA chips"]
    assert len(call(ctx, "search_events", query="x", limit=50)["events"]) == 2  # clamped to 1..10
    assert "error" in call(ctx, "search_events", query="x", company="Nobody Inc")


def test_get_event_and_unknown_refs(stored):
    ctx = make_ctx(stored)
    call(ctx, "search_events", query="nvidia chips")
    detail = call(ctx, "get_event", ref="E_1")
    assert detail["title"] == "CA chips" and detail["articles"][0]["link"] == "https://x.test/n"
    assert not UUID_RE.search(json.dumps(detail))
    assert call(ctx, "get_event", ref="E_99") == {"error": "unknown ref E_99"}
    assert call(make_ctx(stored, stored["other"]), "get_event", ref="E_1") == {"error": "unknown ref E_1"}


def test_search_articles_links_their_event(stored):
    ctx = make_ctx(stored)
    [article] = call(ctx, "search_articles", query="nvidia chips")["articles"]
    assert article["ref"] == "A_1" and article["event_ref"] == "E_1" and article["link"] == "https://x.test/n"
    assert not UUID_RE.search(json.dumps(article))


def test_follow_and_unfollow(stored, app_db):
    ctx = make_ctx(stored)
    assert call(ctx, "follow", type="company", name="Anthropic") == {"ok": True, "label": "Anthropic"}
    assert call(ctx, "follow", type="location", name="Malaysia") == {"ok": True, "label": "Malaysia"}
    assert call(ctx, "follow", type="keyword", name="economy") == {"ok": True, "label": "economy"}
    assert "error" in call(ctx, "follow", type="location", name="Atlantis")
    assert "error" in call(ctx, "follow", type="planet", name="Mars")
    assert call(ctx, "unfollow", type="location", name="MY") == {"ok": True, "label": "Malaysia"}
    with app_db.connect() as conn:
        assert conn.execute("SELECT count(*) FROM user_locations").fetchone()[0] == 0
        assert conn.execute("SELECT count(*) FROM user_companies").fetchone()[0] == 1
        assert conn.execute("SELECT count(*) FROM user_topic_interest").fetchone()[0] == 0  # follows are not signals


def test_import_interests_tool(stored):
    items = call(make_ctx(stored), "import_interests", text="TELLME-INTERESTS v1\nlocations: Malaysia")["items"]
    assert items == [{"type": "location", "text": "Malaysia", "status": "added"}]
    assert "error" in call(make_ctx(stored), "import_interests", text="no header")
