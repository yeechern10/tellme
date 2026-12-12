"""Semantic search over stored events and articles (pgvector, cosine distance; the HNSW indexes apply)."""

from datetime import datetime
from typing import Optional
from uuid import UUID

import psycopg

from ..domain import Event
from .retrieve import _LISTABLE, _events_with_details
from .schema import TABLE_NAMES


def search_events(cursor: psycopg.Cursor, vector: list[float], limit: int, since: Optional[datetime] = None,
                  until: Optional[datetime] = None, location: Optional[str] = None,
                  company_id: Optional[UUID] = None, keyword_id: Optional[UUID] = None) -> list[Event]:
    """Listable events nearest to `vector`, with details. `location` (ISO code) includes subdivisions of a
    country; `keyword_id` includes the keywords below it."""
    cursor.execute(f"""
        SELECT e.id FROM {TABLE_NAMES['events']} AS e
        WHERE {_LISTABLE} AND e.embedding IS NOT NULL
          AND (%(since)s::timestamptz IS NULL OR e.published_at_range_end >= %(since)s::timestamptz)
          AND (%(until)s::timestamptz IS NULL OR e.published_at_range_start <= %(until)s::timestamptz)
          AND (%(location)s::text IS NULL OR EXISTS (
                SELECT 1 FROM {TABLE_NAMES['event_locations']} AS el
                JOIN {TABLE_NAMES['locations']} AS l ON l.code = el.location_code
                WHERE el.event_id = e.id AND (l.code = %(location)s::text OR l.parent_code = %(location)s::text)))
          AND (%(company)s::uuid IS NULL OR EXISTS (
                SELECT 1 FROM {TABLE_NAMES['event_companies']} AS ec
                WHERE ec.event_id = e.id AND ec.company_id = %(company)s::uuid))
          AND (%(keyword)s::uuid IS NULL OR EXISTS (
                SELECT 1 FROM {TABLE_NAMES['event_keyword_relationships']} AS ekr
                JOIN {TABLE_NAMES['keywords']} AS k ON k.id = ekr.keyword_id
                WHERE ekr.event_id = e.id
                  AND k.path <@ (SELECT path FROM {TABLE_NAMES['keywords']} WHERE id = %(keyword)s::uuid)))
        ORDER BY e.embedding <=> %(v)s::vector, e.id
        LIMIT %(limit)s""",
        {"v": [float(x) for x in vector], "since": since, "until": until, "location": location,
         "company": company_id, "keyword": keyword_id, "limit": limit})
    return _events_with_details(cursor, [row["id"] for row in cursor.fetchall()])


def search_articles(cursor: psycopg.Cursor, vector: list[float], limit: int,
                    since: Optional[datetime] = None) -> list[dict]:
    """Non-discarded articles nearest to `vector`: id, title, source, published_at, link, snippet and the id of
    one event they belong to (or None)."""
    cursor.execute(f"""
        SELECT a.id, a.title, a.source, a.published_at, a.link, a.snippet,
               (SELECT ear.event_id FROM {TABLE_NAMES['event_article_relationships']} AS ear
                WHERE ear.article_id = a.id LIMIT 1) AS event_id
        FROM {TABLE_NAMES['articles']} AS a
        WHERE a.embedding IS NOT NULL AND a.discarded IS NOT TRUE
          AND (%(since)s::timestamptz IS NULL OR a.published_at >= %(since)s::timestamptz)
        ORDER BY a.embedding <=> %(v)s::vector, a.id
        LIMIT %(limit)s""", {"v": [float(x) for x in vector], "since": since, "limit": limit})
    return cursor.fetchall()
