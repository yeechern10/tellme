"""Apply versioned SQL migrations.

A fresh database is built from ``sql/init.sql`` (the Postgres container runs it on first start); every
file in ``sql/migrations/`` is then applied once, in file-name order, and recorded in ``schema_migrations``.
``init.sql`` is the frozen base schema: schema changes go in a new ``NNN_description.sql`` migration.

Usage (from apps/back):  uv run migrate            # apply pending migrations
                         uv run migrate --status   # list applied and pending, change nothing
"""

import argparse
from pathlib import Path

import psycopg

from ..core.paths import ROOT_DIR

MIGRATIONS_DIR = ROOT_DIR / "sql" / "migrations"

_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version     TEXT PRIMARY KEY,
    applied_at  TIMESTAMPTZ NOT NULL DEFAULT now()
)
"""


def migration_files(migrations_dir: Path = MIGRATIONS_DIR) -> list[Path]:
    return sorted(migrations_dir.glob("*.sql"), key=lambda p: p.name)


def applied_versions(conn: psycopg.Connection) -> set[str]:
    conn.execute(_CREATE_TABLE)
    return {row[0] for row in conn.execute("SELECT version FROM schema_migrations")}


def pending_migrations(conn: psycopg.Connection, migrations_dir: Path = MIGRATIONS_DIR,
                       read_only: bool = False) -> list[Path]:
    """Migration files not yet applied. `read_only` never creates `schema_migrations` (the API's database user
    may not create tables); a database without that table has every migration pending."""
    if read_only:
        exists = conn.execute("SELECT to_regclass('schema_migrations') IS NOT NULL").fetchone()[0]
        done = {row[0] for row in conn.execute("SELECT version FROM schema_migrations")} if exists else set()
    else:
        done = applied_versions(conn)
    return [p for p in migration_files(migrations_dir) if p.stem not in done]


def apply_migrations(conn: psycopg.Connection, migrations_dir: Path = MIGRATIONS_DIR) -> list[str]:
    """Apply each pending migration in its own transaction. Returns the versions applied."""
    applied = []
    for path in pending_migrations(conn, migrations_dir):
        with conn.transaction():
            # No parameters, so psycopg sends the file as one simple query (multiple statements allowed).
            conn.execute(path.read_text(encoding="utf-8"))
            conn.execute("INSERT INTO schema_migrations (version) VALUES (%s)", (path.stem,))
        applied.append(path.stem)
    return applied


def main() -> None:
    from ..core.config import settings

    parser = argparse.ArgumentParser(description="Apply pending SQL migrations from sql/migrations/.")
    parser.add_argument("--status", action="store_true", help="list applied and pending migrations only")
    args = parser.parse_args()

    with psycopg.connect(settings.pg_connection_string, autocommit=True) as conn:
        if args.status:
            done = applied_versions(conn)
            for path in migration_files():
                print(f"{'applied' if path.stem in done else 'pending'}  {path.stem}")
            return
        applied = apply_migrations(conn)
    print(f"Applied {len(applied)} migration(s): {', '.join(applied) or 'none pending'}")


if __name__ == "__main__":
    main()
