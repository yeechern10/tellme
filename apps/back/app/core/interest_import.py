"""Interests exported from a user's own chat AI, in a fixed text format parsed by code (never by an LLM, so the
pasted text cannot instruct anything). Imported items are pinned (followed)."""

import re
from uuid import UUID

import psycopg

from ..db import users as db_users
from ..db.schema import TABLE_NAMES
from .interests import resolve_company, resolve_keyword, resolve_location

HEADER = "TELLME-INTERESTS v1"
MAX_ITEMS = 50
_FIELDS = {"companies": "company", "locations": "location", "topics": "keyword"}

EXPORT_PROMPT = f"""Based on everything you know about me from our conversations, list the news topics I care about.
Reply with exactly this block and nothing else (no explanations, no extra lines):

{HEADER}
companies: <companies I follow or ask about, separated by ;>
locations: <countries, states or regions I care about, separated by ;  e.g. Malaysia; California, United States>
topics: <subjects I follow in the news, a few words each, separated by ;  e.g. semiconductors; interest rates>

Leave a line's list empty if you know nothing for it. Include at most 20 items per line, most important first."""


def parse_interests(text: str) -> dict[str, list[str]]:
    """{'companies': [...], 'locations': [...], 'topics': [...]} from the export block. Header names are
    case-insensitive; items are trimmed, blanks and case-insensitive duplicates dropped, each list capped at 50.
    Unknown lines are ignored. Raises ValueError without the header line."""
    lines = [line.strip() for line in (text or "").splitlines()]
    if HEADER.lower() not in (line.lower() for line in lines):
        raise ValueError(f"missing {HEADER} header")
    result: dict[str, list[str]] = {name: [] for name in _FIELDS}
    for line in lines:
        match = re.match(r"^(\w+)\s*:(.*)$", line)
        if not match or match.group(1).lower() not in result:
            continue
        items = result[match.group(1).lower()]
        seen = {i.lower() for i in items}
        for item in (part.strip() for part in match.group(2).split(";")):
            if item and item.lower() not in seen and len(items) < MAX_ITEMS:
                items.append(item)
                seen.add(item.lower())
    return result


def _followed(cursor: psycopg.Cursor, user_id: UUID, topic_type: str, key) -> bool:
    table, column = {"company": ("user_companies", "company_id"), "location": ("user_locations", "location_code"),
                     "keyword": ("user_keywords", "keyword_id")}[topic_type]
    cursor.execute(f"SELECT 1 FROM {TABLE_NAMES[table]} WHERE user_id = %s AND {column} = %s", (user_id, key))
    return cursor.fetchone() is not None


def follow(cursor: psycopg.Cursor, user_id: UUID, topic_type: str, key) -> None:
    if topic_type == "company":
        db_users.subscribe_company(cursor, user_id, key)
    elif topic_type == "location":
        db_users.subscribe_location(cursor, user_id, key)
    else:
        db_users.subscribe_keyword(cursor, user_id, key, None)


def resolve(cursor: psycopg.Cursor, topic_type: str, text: str, embedding_model, min_similarity: float):
    """The topic key for `text`: company id (created when new), ISO location code, or keyword id; None if none."""
    if topic_type == "company":
        return resolve_company(cursor, text, create=True)
    if topic_type == "location":
        return resolve_location(cursor, text)
    return resolve_keyword(cursor, text, embedding_model, min_similarity)


def import_interests(cursor: psycopg.Cursor, user_id: UUID, text: str, embedding_model,
                     min_similarity: float) -> list[dict]:
    """Pin every item that resolves. Per item: {type, text, status: added|already|not_matched}, in the order
    companies, locations, topics. Raises ValueError without the header."""
    parsed = parse_interests(text)
    report = []
    for field, topic_type in _FIELDS.items():
        for item in parsed[field]:
            key = resolve(cursor, topic_type, item, embedding_model, min_similarity)
            if key is None:
                status = "not_matched"
            elif _followed(cursor, user_id, topic_type, key):
                status = "already"
            else:
                follow(cursor, user_id, topic_type, key)
                status = "added"
            report.append({"type": topic_type, "text": item, "status": status})
    return report
