"""Where the app gets database connections.

Execution model (decision log, Phase 3): the API process owns one `ConnectionPool`, opened in the FastAPI
lifespan and closed on shutdown. Every unit of work checks out its own connection with `db.connection()` and
returns it when done; connections and cursors are never shared between threads. The context manager commits on
success and rolls back on an exception, so a failed unit (one event's writes) never undoes another.
CLI tools and tests use `DirectDatabase`, which opens a fresh connection per unit of work instead.
"""

from contextlib import AbstractContextManager, contextmanager
from typing import Iterator, Protocol

import psycopg
from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool

from ..core.config import Settings
from ..core.config import settings as global_settings


class Database(Protocol):
    def connection(self) -> AbstractContextManager[psycopg.Connection]: ...


def _configure(conn: psycopg.Connection) -> None:
    register_vector(conn)  # vector columns load as pgvector.Vector (binary) instead of text to parse


def connect_to_postgres() -> psycopg.Connection:
    """Open a connection from the current global settings. Raises psycopg.OperationalError when it fails."""
    conn = psycopg.connect(global_settings.pg_connection_string)
    _configure(conn)
    return conn


class DirectDatabase:
    """A new connection per unit of work. Reads the global settings each time (tests repoint them)."""

    @contextmanager
    def connection(self) -> Iterator[psycopg.Connection]:
        with connect_to_postgres() as conn:
            yield conn


def open_pool(settings: Settings) -> ConnectionPool:
    """Open the API's pool; fails fast (within 10 s) when the database is unreachable."""
    pool = ConnectionPool(
        settings.pg_connection_string,
        min_size=1,
        max_size=settings.DB_POOL_MAX_SIZE,
        configure=_configure,
        name="tellme",
        open=False,
    )
    pool.open(wait=True, timeout=10)
    return pool
