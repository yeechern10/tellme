"""Users and their subscriptions to keywords, locations and companies. Helpers take a dict_row cursor and raise
on DB errors; the caller owns the transaction."""

from typing import Optional
from uuid import UUID

import psycopg

from .retrieve import LOCATION_COLUMNS
from .schema import TABLE_NAMES

USER_COLUMNS = "id, username, country_code, user_language, created_at"


def create_user(cursor: psycopg.Cursor, username: str, country_code: Optional[str],
                user_language: Optional[str]) -> Optional[dict]:
    """The new user, or None when the username is taken."""
    cursor.execute(f"""INSERT INTO {TABLE_NAMES['users']} (username, country_code, user_language)
                       VALUES (%s, %s, %s) ON CONFLICT (username) DO NOTHING RETURNING {USER_COLUMNS}""",
                   (username, country_code, user_language))
    return cursor.fetchone()


def get_user(cursor: psycopg.Cursor, user_id: UUID) -> Optional[dict]:
    cursor.execute(f"SELECT {USER_COLUMNS} FROM {TABLE_NAMES['users']} WHERE id = %s", (user_id,))
    return cursor.fetchone()


def update_user(cursor: psycopg.Cursor, user_id: UUID, fields: dict) -> Optional[dict]:
    """Set the given columns (username, country_code, user_language). Raises UniqueViolation for a taken name."""
    allowed = {k: v for k, v in fields.items() if k in ("username", "country_code", "user_language")}
    if not allowed:
        return get_user(cursor, user_id)
    assignments = ", ".join(f"{column} = %({column})s" for column in allowed)
    cursor.execute(f"UPDATE {TABLE_NAMES['users']} SET {assignments} WHERE id = %(id)s RETURNING {USER_COLUMNS}",
                   {**allowed, "id": user_id})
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


def subscription_queries(cursor: psycopg.Cursor, limit: int) -> list[str]:
    """Search queries for every user's subscribed companies and locations, the most-subscribed first, without
    duplicates, at most `limit`. A company is searched by name; a subdivision as '<name>, <country>'."""
    cursor.execute(f"""
        SELECT query, max(subscribers) AS subscribers FROM (
            SELECT c.name AS query, count(*) AS subscribers
            FROM {TABLE_NAMES['user_companies']} AS uc JOIN {TABLE_NAMES['companies']} AS c ON c.id = uc.company_id
            GROUP BY c.id, c.name
          UNION ALL
            SELECT CASE WHEN l.kind = 'subdivision' THEN l.name || ', ' || country.name ELSE l.name END,
                   count(*)
            FROM {TABLE_NAMES['user_locations']} AS ul
            JOIN {TABLE_NAMES['locations']} AS l ON l.code = ul.location_code
            JOIN {TABLE_NAMES['locations']} AS country ON country.code = l.country_code
            GROUP BY l.code, l.kind, l.name, country.name) AS q
        GROUP BY query
        ORDER BY subscribers DESC, query""")
    queries: list[str] = []
    seen: set[str] = set()
    for row in cursor.fetchall():
        key = " ".join(row["query"].lower().split())
        if key not in seen:
            seen.add(key)
            queries.append(row["query"])
    return queries[:limit]
