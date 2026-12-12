"""Turning what a user mentions into topics: keyword by embedding, location by ISO code or name, company by
name or alias. Each returns None when nothing matches."""

from typing import Optional
from uuid import UUID

import psycopg

from ..db.insert_record import find_company, upsert_company
from ..db.retrieve import get_locations
from ..db.schema import TABLE_NAMES
from ..llm.embedding import embed_texts


def decayed(score: float, age_days: float, half_life_days: float) -> float:
    return score * 0.5 ** (age_days / half_life_days)


def resolve_keyword(cursor: psycopg.Cursor, text: str, embedding_model, min_similarity: float) -> Optional[UUID]:
    """The keyword nearest to `text` by embedding, when its cosine similarity is at least `min_similarity`."""
    if not text or not text.strip():
        return None
    [vector] = embed_texts([text.strip()], embedding_model)
    cursor.execute(f"""SELECT id, embedding <=> %(v)s::vector AS distance FROM {TABLE_NAMES['keywords']}
                       WHERE embedding IS NOT NULL ORDER BY embedding <=> %(v)s::vector LIMIT 1""",
                   {"v": [float(x) for x in vector]})
    row = cursor.fetchone()
    if row is None or 1 - row["distance"] < min_similarity:
        return None
    return row["id"]


def resolve_location(cursor: psycopg.Cursor, value: str) -> Optional[str]:
    """An ISO code (an unknown subdivision falls back to its country), a location name (countries first), or
    '<subdivision>, <country>' by names."""
    raw = (value or "").strip()
    if not raw:
        return None
    code = raw.upper()
    if code in get_locations(cursor, [code]):
        return code
    if "-" in code and len(code.split("-")[0]) == 2:
        country = code.split("-")[0]
        found = get_locations(cursor, [country]).get(country)
        if found is not None and found.kind == "country":
            return country
    if "," in raw:
        part, country_name = (p.strip() for p in raw.rsplit(",", 1))
        cursor.execute(f"""SELECT l.code FROM {TABLE_NAMES['locations']} AS l
                           JOIN {TABLE_NAMES['locations']} AS p ON p.code = l.parent_code
                           WHERE lower(l.name) = lower(%s) AND lower(p.name) = lower(%s) LIMIT 1""",
                       (part, country_name))
        row = cursor.fetchone()
        if row:
            return row["code"]
    cursor.execute(f"""SELECT code FROM {TABLE_NAMES['locations']} WHERE lower(name) = lower(%s)
                       ORDER BY (kind = 'country') DESC, code LIMIT 1""", (raw,))
    row = cursor.fetchone()
    return row["code"] if row else None


def resolve_company(cursor: psycopg.Cursor, name: str, create: bool) -> Optional[UUID]:
    """The company `name` names (normalized name, then alias); created when `create` and unknown."""
    try:
        company = find_company(cursor, name)
    except LookupError:
        return None
    if company is None and create:
        try:
            company = upsert_company(cursor, name)
        except ValueError:
            return None
    return company.id if company else None
