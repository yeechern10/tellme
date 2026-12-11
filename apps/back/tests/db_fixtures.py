"""pgvector Postgres for tests: one container per session, one fresh database per test.

A fresh database is built the same way as production: sql/init.sql, then every migration.
"""

import itertools
from dataclasses import dataclass

import psycopg
import pytest

from app.core.paths import ROOT_DIR
from app.db.migrate import apply_migrations

PGVECTOR_IMAGE = "pgvector/pgvector:0.8.7-pg18-trixie"  # same image as docker/pg-db-docker-compose.yml
INIT_SQL = ROOT_DIR / "sql" / "init.sql"

_counter = itertools.count(1)


@dataclass(frozen=True)
class Database:
    host: str
    port: int
    user: str
    password: str
    dbname: str

    @property
    def conninfo(self) -> str:
        return f"postgresql://{self.user}:{self.password}@{self.host}:{self.port}/{self.dbname}"

    def connect(self, **kwargs) -> psycopg.Connection:
        return psycopg.connect(self.conninfo, **kwargs)


PG_CONTAINER = None  # the session's Postgres container, for tests that run psql inside it


def run_psql(dbname: str, script: str, **variables: str) -> str:
    """Run a psql script inside the test Postgres container as the superuser. Raises on any SQL error."""
    args = " ".join(f"-v {k}='{v}'" for k, v in variables.items())
    command = f"psql -v ON_ERROR_STOP=1 -U test -d {dbname} {args} <<'PSQL_EOF'\n{script}\nPSQL_EOF"
    code, output = PG_CONTAINER.exec(["sh", "-c", command])
    text = output.decode() if isinstance(output, bytes) else str(output)
    if code != 0:
        raise RuntimeError(f"psql failed ({code}): {text}")
    return text


@pytest.fixture(scope="session")
def pg_server():
    try:
        from testcontainers.community.postgres import PostgresContainer
    except ImportError:  # pragma: no cover
        pytest.skip("testcontainers is not installed")
    try:
        container = PostgresContainer(PGVECTOR_IMAGE, username="test", password="test", dbname="postgres", driver=None)
        container.start()
    except Exception as exc:  # noqa: BLE001 - Docker not running is an environment problem, not a test failure
        pytest.skip(f"Docker/pgvector container unavailable: {exc}")
    global PG_CONTAINER
    PG_CONTAINER = container
    try:
        yield Database(
            host=container.get_container_host_ip(),
            port=int(container.get_exposed_port(5432)),
            user="test",
            password="test",
            dbname="postgres",
        )
    finally:
        container.stop()


def create_database(server: Database, *, run_init_sql: bool = True, run_migrations: bool = True) -> Database:
    name = f"t_{next(_counter)}"
    with server.connect(autocommit=True) as admin:
        admin.execute(f"CREATE DATABASE {name}")
    db = Database(server.host, server.port, server.user, server.password, name)
    with db.connect(autocommit=True) as conn:
        if run_init_sql:
            conn.execute(INIT_SQL.read_text(encoding="utf-8"))
        if run_migrations:
            apply_migrations(conn)
    return db


@pytest.fixture
def fresh_db(pg_server) -> Database:
    return create_database(pg_server)


@pytest.fixture
def app_db(fresh_db, monkeypatch) -> Database:
    """A fresh database that the app's own connect_to_postgres() talks to."""
    from pydantic import SecretStr

    from app.core import config

    monkeypatch.setattr(config.settings, "POSTGRES_HOST", fresh_db.host)
    monkeypatch.setattr(config.settings, "POSTGRES_PORT", fresh_db.port)
    monkeypatch.setattr(config.settings, "POSTGRES_USER", fresh_db.user)
    monkeypatch.setattr(config.settings, "POSTGRES_PASSWORD", SecretStr(fresh_db.password))
    monkeypatch.setattr(config.settings, "POSTGRES_DB", fresh_db.dbname)
    return fresh_db
