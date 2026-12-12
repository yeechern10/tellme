"""Phase 7: the API's database user can read and write rows but not change the schema."""

import psycopg
import pytest

from app.db.migrate import MIGRATIONS_DIR, pending_migrations
from app.core.paths import ENV_PATH
from tests import db_fixtures

pytestmark = pytest.mark.db

ROLE_SQL = (ENV_PATH.parent / "sql" / "roles" / "app_user.sql").read_text(encoding="utf-8")


def test_app_user_reads_and_writes_but_cannot_change_the_schema(fresh_db):
    user = f"app_{fresh_db.dbname}"
    for _ in range(2):  # safe to run again
        db_fixtures.run_psql(fresh_db.dbname, ROLE_SQL, app_user=user, app_password="app-secret")

    def as_app():
        return psycopg.connect(host=fresh_db.host, port=fresh_db.port, dbname=fresh_db.dbname, user=user,
                               password="app-secret", autocommit=True)

    with as_app() as conn:
        assert pending_migrations(conn, MIGRATIONS_DIR, read_only=True) == []  # the API's startup check
        conn.execute("INSERT INTO articles (title, link) VALUES ('t', 'https://a.test')")
        assert conn.execute("SELECT count(*) FROM articles").fetchone()[0] == 1
        conn.execute("INSERT INTO build_jobs (status, request, request_hash) VALUES ('queued', '{}', 'h')")
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute("CREATE TABLE sneaky (id int)")

    with fresh_db.connect(autocommit=True) as admin:  # a later migration, run as the admin user
        admin.execute("CREATE TABLE later_table (id serial PRIMARY KEY, note text)")
    with as_app() as conn:
        conn.execute("INSERT INTO later_table (note) VALUES ('granted by default privileges')")
