"""Phase 3: the retrieve queries use the indexes and load batched data correctly."""

from uuid import UUID

import pytest
from psycopg.rows import dict_row

from app.db.connect_db import DirectDatabase, open_pool
from app.db.retrieve import SIMILAR_ARTICLES_SQL, get_articles_events, get_event_keywords, get_similar_articles
from app.domain import Article, Event
from tests.pipeline.fakes import topic_vector

pytestmark = pytest.mark.db


def _article(conn, link, text):
    return conn.execute("INSERT INTO articles (title, link, embedding) VALUES (%s, %s, %s::vector) RETURNING id",
                        (text, link, str(topic_vector(text)))).fetchone()[0]


def test_similar_articles_query_can_use_the_hnsw_index(app_db):
    with app_db.connect() as conn:
        target = _article(conn, "https://t.test/1", "flood one")
        _article(conn, "https://t.test/2", "flood two")
        conn.execute("SET LOCAL enable_seqscan = off")  # tiny table: show the index is usable, not just chosen
        plan = "\n".join(r[0] for r in conn.execute(
            "EXPLAIN " + SIMILAR_ARTICLES_SQL.replace("%(vector)s", "%(v)s"),
            {"v": str(topic_vector("flood")), "id": target, "top_k": 5}).fetchall())
    assert "idx_articles_embedding" in plan, plan


def test_similar_articles_skip_text_and_link_both_ways(app_db):
    with app_db.connect() as conn:
        a = _article(conn, "https://t.test/a", "flood a")
        b = _article(conn, "https://t.test/b", "flood b")
        _article(conn, "https://t.test/c", "election c")
        conn.execute("UPDATE articles SET content = 'long text'")
        articles = {a: Article(id=a, title="flood a", link="https://t.test/a")}  # embedding not in memory
        assert get_similar_articles(conn.cursor(row_factory=dict_row), a, articles) == [b]
    assert articles[b].content is None and articles[b].embedded  # context only: no text loaded
    assert articles[a].similar_article_ids == {b} and articles[b].similar_article_ids == {a}


def test_events_and_keywords_load_in_batches(app_db):
    with app_db.connect() as conn:
        a1, a2 = _article(conn, "https://t.test/1", "x"), _article(conn, "https://t.test/2", "y")
        e = conn.execute("INSERT INTO events (title) VALUES ('E') RETURNING id").fetchone()[0]
        conn.execute("INSERT INTO event_article_relationships VALUES (%s, %s), (%s, %s)", (e, a1, e, a2))
        root = conn.execute("INSERT INTO keywords (label) VALUES ('Disaster') RETURNING id").fetchone()[0]
        leaf = conn.execute("INSERT INTO keywords (label, parent_id) VALUES ('Floods', %s) RETURNING id",
                            (root,)).fetchone()[0]
        conn.execute("INSERT INTO event_keyword_relationships (event_id, keyword_id, relevance_score) "
                     "VALUES (%s, %s, 0.4), (%s, %s, 0.9)", (e, root, e, leaf))
        cursor = conn.cursor(row_factory=dict_row)
        articles = [Article(id=a1, title="x", link="l1"), Article(id=a2, title="y", link="l2")]
        events: dict[UUID, Event] = {}

        assert get_articles_events(cursor, articles, events) == {e}
        assert events[e].article_ids == {a1, a2} and set(events[e].articles) == {a1, a2}
        assert all(a.event_ids == {e} for a in articles)

        keywords = {}
        assert get_event_keywords(cursor, events[e], keywords) == [leaf, root]
        assert keywords[leaf].path_str == "Disaster > Floods" and keywords[root].path_str == "Disaster"


def test_pool_and_direct_connections_load_vectors(app_db):
    from app.core import config

    pool = open_pool(config.settings)
    try:
        for source in (pool, DirectDatabase()):
            with source.connection() as conn:
                value = conn.execute("SELECT '[1,2]'::vector").fetchone()[0]
                assert value.to_list() == [1.0, 2.0]
    finally:
        pool.close()
