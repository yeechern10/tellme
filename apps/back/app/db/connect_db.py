import psycopg

from ..core.config import settings


def connect_to_postgres() -> psycopg.Connection:
    """Open a connection from the current settings. Raises psycopg.OperationalError when it fails."""
    return psycopg.connect(settings.pg_connection_string)
