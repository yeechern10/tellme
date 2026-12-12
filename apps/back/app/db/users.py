"""Users and their subscriptions to keywords, locations and companies. Helpers take a dict_row cursor and raise
on DB errors; the caller owns the transaction."""

from typing import Optional
from uuid import UUID

import psycopg

from .retrieve import LOCATION_COLUMNS
from .schema import TABLE_NAMES

USER_COLUMNS = "id, username, country_code, user_language, created_at, email, onboarded_at"


def create_user(cursor: psycopg.Cursor, username: str, country_code: Optional[str],
                user_language: Optional[str], password_hash: Optional[str] = None,
                email: Optional[str] = None) -> Optional[dict]:
    """The new user, or None when the username or the email is taken (both compared case-insensitively)."""
    cursor.execute(f"""INSERT INTO {TABLE_NAMES['users']}
                           (username, country_code, user_language, password_hash, email)
                       VALUES (%s, %s, %s, %s, %s) ON CONFLICT DO NOTHING RETURNING {USER_COLUMNS}""",
                   (username, country_code, user_language, password_hash, email))
    return cursor.fetchone()


def email_taken(cursor: psycopg.Cursor, email: str) -> bool:
    cursor.execute(f"SELECT 1 FROM {TABLE_NAMES['users']} WHERE lower(email) = lower(%s)", (email,))
    return cursor.fetchone() is not None


def get_user(cursor: psycopg.Cursor, user_id: UUID) -> Optional[dict]:
    cursor.execute(f"SELECT {USER_COLUMNS} FROM {TABLE_NAMES['users']} WHERE id = %s", (user_id,))
    return cursor.fetchone()


def update_user(cursor: psycopg.Cursor, user_id: UUID, fields: dict) -> Optional[dict]:
    """Set the given columns (username, country_code, user_language, email). Raises UniqueViolation for a taken
    name or email."""
    allowed = {k: v for k, v in fields.items() if k in ("username", "country_code", "user_language", "email")}
    if not allowed:
        return get_user(cursor, user_id)
    assignments = ", ".join(f"{column} = %({column})s" for column in allowed)
    cursor.execute(f"UPDATE {TABLE_NAMES['users']} SET {assignments} WHERE id = %(id)s RETURNING {USER_COLUMNS}",
                   {**allowed, "id": user_id})
    return cursor.fetchone()


def follow_count(cursor: psycopg.Cursor, user_id: UUID) -> int:
    """Keywords + locations + companies the user follows."""
    cursor.execute(f"""SELECT (SELECT count(*) FROM {TABLE_NAMES['user_keywords']} WHERE user_id = %(u)s)
                            + (SELECT count(*) FROM {TABLE_NAMES['user_locations']} WHERE user_id = %(u)s)
                            + (SELECT count(*) FROM {TABLE_NAMES['user_companies']} WHERE user_id = %(u)s) AS n""",
                   {"u": user_id})
    return cursor.fetchone()["n"]


def complete_onboarding(cursor: psycopg.Cursor, user_id: UUID) -> Optional[dict]:
    """Mark the sign-up interest step done; the first time is kept. Returns the user."""
    cursor.execute(f"""UPDATE {TABLE_NAMES['users']} SET onboarded_at = COALESCE(onboarded_at, now())
                       WHERE id = %s RETURNING {USER_COLUMNS}""", (user_id,))
    return cursor.fetchone()


def delete_user(cursor: psycopg.Cursor, user_id: UUID) -> bool:
    cursor.execute(f"DELETE FROM {TABLE_NAMES['users']} WHERE id = %s", (user_id,))
    return cursor.rowcount > 0


def subscribe_keyword(cursor: psycopg.Cursor, user_id: UUID, keyword_id: UUID,
                      interest_level: Optional[float]) -> None:
    cursor.execute(f"""INSERT INTO {TABLE_NAMES['user_keywords']} (user_id, keyword_id, interest_level)
                       VALUES (%s, %s, %s) ON CONFLICT (user_id, keyword_id) DO UPDATE
                       SET interest_level = EXCLUDED.interest_level, last_updated = now()""",
                   (user_id, keyword_id, interest_level))


def unsubscribe_keyword(cursor: psycopg.Cursor, user_id: UUID, keyword_id: UUID) -> None:
    cursor.execute(f"DELETE FROM {TABLE_NAMES['user_keywords']} WHERE user_id = %s AND keyword_id = %s",
                   (user_id, keyword_id))


def subscribe_location(cursor: psycopg.Cursor, user_id: UUID, code: str) -> None:
    cursor.execute(f"""INSERT INTO {TABLE_NAMES['user_locations']} (user_id, location_code) VALUES (%s, %s)
                       ON CONFLICT DO NOTHING""", (user_id, code))


def unsubscribe_location(cursor: psycopg.Cursor, user_id: UUID, code: str) -> None:
    cursor.execute(f"DELETE FROM {TABLE_NAMES['user_locations']} WHERE user_id = %s AND location_code = %s",
                   (user_id, code))


def subscribe_company(cursor: psycopg.Cursor, user_id: UUID, company_id: UUID) -> None:
    cursor.execute(f"""INSERT INTO {TABLE_NAMES['user_companies']} (user_id, company_id) VALUES (%s, %s)
                       ON CONFLICT DO NOTHING""", (user_id, company_id))


def unsubscribe_company(cursor: psycopg.Cursor, user_id: UUID, company_id: UUID) -> None:
    cursor.execute(f"DELETE FROM {TABLE_NAMES['user_companies']} WHERE user_id = %s AND company_id = %s",
                   (user_id, company_id))


def get_subscriptions(cursor: psycopg.Cursor, user_id: UUID) -> dict[str, list[dict]]:
    """The user's keyword, location and company subscriptions, each sorted for display."""
    cursor.execute(f"""
        SELECT k.source_id, k.label, uk.interest_level,
               (SELECT string_agg(a.label, ' > ' ORDER BY nlevel(a.path)) FROM {TABLE_NAMES['keywords']} a
                WHERE a.path @> k.path) AS path_str
        FROM {TABLE_NAMES['user_keywords']} AS uk JOIN {TABLE_NAMES['keywords']} AS k ON k.id = uk.keyword_id
        WHERE uk.user_id = %s ORDER BY k.label, k.source_id""", (user_id,))
    keywords = cursor.fetchall()
    cursor.execute(f"""SELECT {LOCATION_COLUMNS} FROM {TABLE_NAMES['user_locations']} AS ul
                       JOIN {TABLE_NAMES['locations']} AS l ON l.code = ul.location_code
                       WHERE ul.user_id = %s ORDER BY l.name, l.code""", (user_id,))
    locations = cursor.fetchall()
    cursor.execute(f"""SELECT c.id, c.name FROM {TABLE_NAMES['user_companies']} AS uc
                       JOIN {TABLE_NAMES['companies']} AS c ON c.id = uc.company_id
                       WHERE uc.user_id = %s ORDER BY c.name, c.id""", (user_id,))
    return {"keywords": keywords, "locations": locations, "companies": cursor.fetchall()}


def subscription_queries(cursor: psycopg.Cursor, user_id: UUID, limit: int) -> list[str]:
    """Search queries for one user's followed companies (by name, first) and locations (a subdivision as
    '<name>, <country>'), sorted by text, without duplicates, at most `limit`."""
    cursor.execute(f"""
        SELECT c.name AS query, 0 AS kind
        FROM {TABLE_NAMES['user_companies']} AS uc JOIN {TABLE_NAMES['companies']} AS c ON c.id = uc.company_id
        WHERE uc.user_id = %(user_id)s
      UNION ALL
        SELECT CASE WHEN l.kind = 'subdivision' THEN l.name || ', ' || country.name ELSE l.name END, 1
        FROM {TABLE_NAMES['user_locations']} AS ul
        JOIN {TABLE_NAMES['locations']} AS l ON l.code = ul.location_code
        JOIN {TABLE_NAMES['locations']} AS country ON country.code = l.country_code
        WHERE ul.user_id = %(user_id)s
        ORDER BY kind, query""", {"user_id": user_id})
    queries: list[str] = []
    seen: set[str] = set()
    for row in cursor.fetchall():
        key = " ".join(row["query"].lower().split())
        if key not in seen:
            seen.add(key)
            queries.append(row["query"])
    return queries[:limit]


# ---------- credentials and sessions ----------

def get_user_credentials(cursor: psycopg.Cursor, username: str) -> Optional[dict]:
    """id and password_hash for a (normalized) username, or None."""
    cursor.execute(f"SELECT id, password_hash FROM {TABLE_NAMES['users']} WHERE lower(username) = %s",
                   (username,))
    return cursor.fetchone()


def get_password_hash(cursor: psycopg.Cursor, user_id: UUID) -> Optional[str]:
    cursor.execute(f"SELECT password_hash FROM {TABLE_NAMES['users']} WHERE id = %s", (user_id,))
    row = cursor.fetchone()
    return row["password_hash"] if row else None


def set_password(cursor: psycopg.Cursor, user_id: UUID, password_hash: str) -> None:
    cursor.execute(f"UPDATE {TABLE_NAMES['users']} SET password_hash = %s WHERE id = %s", (password_hash, user_id))


def create_session(cursor: psycopg.Cursor, user_id: UUID, token_hash: bytes, ttl_days: int):
    """Store a session; returns its expiry, fixed now."""
    cursor.execute("""INSERT INTO sessions (user_id, token_hash, expires_at)
                      VALUES (%s, %s, now() + make_interval(days => %s)) RETURNING expires_at""",
                   (user_id, token_hash, ttl_days))
    return cursor.fetchone()["expires_at"]


def get_session_user(cursor: psycopg.Cursor, token_hash: bytes) -> Optional[dict]:
    """The user of a live (unexpired, unrevoked) session, touching last_used_at; None otherwise."""
    columns = ", ".join(f"u.{c.strip()}" for c in USER_COLUMNS.split(","))
    cursor.execute(f"""UPDATE sessions AS s SET last_used_at = now()
                       FROM {TABLE_NAMES['users']} AS u
                       WHERE s.token_hash = %s AND s.user_id = u.id AND s.expires_at > now()
                             AND s.revoked_at IS NULL
                       RETURNING {columns}""", (token_hash,))
    return cursor.fetchone()


def delete_session(cursor: psycopg.Cursor, token_hash: bytes) -> None:
    cursor.execute("DELETE FROM sessions WHERE token_hash = %s", (token_hash,))


def delete_user_sessions(cursor: psycopg.Cursor, user_id: UUID, keep_token_hash: Optional[bytes] = None) -> int:
    cursor.execute("DELETE FROM sessions WHERE user_id = %s AND token_hash IS DISTINCT FROM %s",
                   (user_id, keep_token_hash))
    return cursor.rowcount


def delete_expired_sessions(cursor: psycopg.Cursor) -> int:
    cursor.execute("DELETE FROM sessions WHERE expires_at <= now() OR revoked_at IS NOT NULL")
    return cursor.rowcount
