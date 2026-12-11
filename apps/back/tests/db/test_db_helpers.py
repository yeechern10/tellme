"""Phase 1 target behaviour of the DB helpers and the schema (written failing before the fixes)."""

from uuid import uuid4

import psycopg
import pytest
from psycopg.rows import dict_row
from pydantic import SecretStr

from app.db.insert_record import insert_articles_record, insert_event_keyword_relationship
from app.db.retrieve import get_article_event
from app.domain import Article

pytestmark = [pytest.mark.db, pytest.mark.target]


def test_article_insert_returns_existing_row_on_conflict_inside_a_transaction(app_db):
    article = Article(title="Quote", link="https://t.test/it's-here")  # a quote broke the old conflict SQL
    with app_db.connect() as conn, conn.transaction():
        first, inserted = insert_articles_record(conn, article)
        again, inserted_again = insert_articles_record(conn, Article(title="Quote 2", link=article.link))
        assert inserted and not inserted_again
        assert again.id == first.id and again.title == "Quote"
        # The surrounding transaction is still usable.
        assert conn.execute("SELECT count(*) FROM articles").fetchone()[0] == 1


def _event_and_keyword(conn):
    event_id = conn.execute("INSERT INTO events (title) VALUES ('E') RETURNING id").fetchone()[0]
    keyword_id = conn.execute("INSERT INTO keywords (label) VALUES ('K') RETURNING id").fetchone()[0]
    return event_id, keyword_id


def test_keyword_relationship_failure_does_not_abort_the_transaction(app_db):
    with app_db.connect() as conn, conn.transaction():
        event_id, keyword_id = _event_and_keyword(conn)
        cursor = conn.cursor(row_factory=dict_row)
        assert insert_event_keyword_relationship(cursor, event_id, keyword_id, 0.5, "first")
        assert insert_event_keyword_relationship(cursor, event_id, keyword_id, 0.9, "again")  # upsert
        assert not insert_event_keyword_relationship(cursor, event_id, uuid4(), 0.1)  # FK violation
        rows = conn.execute("SELECT relevance_score, reason FROM event_keyword_relationships").fetchall()
        assert rows == [(pytest.approx(0.9), "again")]


def test_get_article_event_returns_a_set_and_raises_on_db_errors(app_db):
    with app_db.connect() as conn:
        article_id = conn.execute(
            "INSERT INTO articles (title, link) VALUES ('A', 'https://t.test/a') RETURNING id").fetchone()[0]
        article = Article(id=article_id, title="A", link="https://t.test/a")
        assert get_article_event(conn.cursor(row_factory=dict_row), article, {}) == set()

        broken = conn.cursor(row_factory=dict_row)
        with pytest.raises(psycopg.errors.DivisionByZero):
            broken.execute("SELECT 1/0")
        with pytest.raises(psycopg.Error):
            get_article_event(broken, article, {})  # aborted transaction: an error, not None


def test_connect_to_postgres_raises_instead_of_returning_none(app_db, monkeypatch):
    from app.core import config
    from app.db.connect_db import connect_to_postgres

    monkeypatch.setattr(config.settings, "POSTGRES_PASSWORD", SecretStr("wrong-password"))
    with pytest.raises(psycopg.OperationalError):
        connect_to_postgres()


def test_reparenting_a_keyword_moves_its_descendants(app_db):
    with app_db.connect() as conn, conn.transaction():
        def add(label, parent=None):
            return conn.execute("INSERT INTO keywords (label, parent_id) VALUES (%s, %s) RETURNING id",
                                (label, parent)).fetchone()[0]

        a, b = add("A"), add("B")
        c = add("C", a)
        d = add("D", c)
        conn.execute("UPDATE keywords SET parent_id = %s WHERE id = %s", (b, c))
        paths = dict(conn.execute("SELECT label, path::text FROM keywords").fetchall())
        assert paths["C"].startswith(paths["B"] + ".")
        assert paths["D"] == paths["C"] + "." + str(d).replace("-", "_")
