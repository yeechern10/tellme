import pytest

from app.db.migrate import apply_migrations, migration_files, pending_migrations
from tests.db_fixtures import create_database

pytestmark = pytest.mark.db

EXPECTED_TABLES = {
    "users", "keywords", "user_keywords", "articles", "events", "user_article_interactions",
    "user_event_interactions", "event_article_relationships", "event_keyword_relationships", "sessions",
    "schema_migrations", "build_jobs",
    # 004
    "locations", "companies", "event_locations", "event_companies", "user_locations", "user_companies",
}


def _tables(conn) -> set[str]:
    rows = conn.execute("SELECT tablename FROM pg_tables WHERE schemaname = 'public'").fetchall()
    return {r[0] for r in rows}


def test_fresh_database_has_full_schema_and_no_pending_migrations(fresh_db):
    with fresh_db.connect(autocommit=True) as conn:
        assert EXPECTED_TABLES <= _tables(conn)
        assert pending_migrations(conn) == []
        recorded = {r[0] for r in conn.execute("SELECT version FROM schema_migrations")}
        assert recorded == {p.stem for p in migration_files()}


def test_migrations_apply_to_an_init_sql_only_database(pg_server):
    # Same state as an existing deployment: built from init.sql before migrations existed.
    db = create_database(pg_server, run_migrations=False)
    with db.connect(autocommit=True) as conn:
        assert apply_migrations(conn) == [p.stem for p in migration_files()]
        assert apply_migrations(conn) == []  # idempotent


def test_failed_migration_rolls_back_and_is_not_recorded(pg_server, tmp_path):
    db = create_database(pg_server, run_migrations=False)
    (tmp_path / "001_ok.sql").write_text("CREATE TABLE mig_ok (id int);", encoding="utf-8")
    (tmp_path / "002_bad.sql").write_text("CREATE TABLE mig_bad (id int); SELECT * FROM missing_table;", encoding="utf-8")
    with db.connect(autocommit=True) as conn:
        with pytest.raises(Exception, match="missing_table"):
            apply_migrations(conn, tmp_path)
        assert "mig_ok" in _tables(conn)
        assert "mig_bad" not in _tables(conn)
        assert [p.name for p in pending_migrations(conn, tmp_path)] == ["002_bad.sql"]
