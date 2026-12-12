"""Learned interests: one fading score per user and topic (keyword, location or company).

A topic is `(topic_type, topic_key)`: the keyword id as text, the ISO location code, or the company id as text.
`score` is stored as of `updated_at` and halves every `half_life_days`; reads apply the decay. Helpers take a
dict_row cursor; the caller owns the transaction."""

from typing import Iterable, Optional
from uuid import UUID

import psycopg

from .schema import TABLE_NAMES

Topic = tuple[str, str]

_DECAYED = "t.score * power(0.5, extract(epoch FROM now() - t.updated_at)::float8 / 86400.0 / %(half_life)s)"


def add_signals(cursor: psycopg.Cursor, user_id: UUID, topics: Iterable[Topic], weight: float,
                half_life_days: float) -> None:
    """Add `weight` to each distinct topic's decayed score."""
    for topic_type, topic_key in dict.fromkeys(topics):
        cursor.execute(f"""
            INSERT INTO {TABLE_NAMES['user_topic_interest']} AS t (user_id, topic_type, topic_key, score)
            VALUES (%(user)s, %(type)s, %(key)s, %(weight)s)
            ON CONFLICT (user_id, topic_type, topic_key) DO UPDATE
            SET score = {_DECAYED} + EXCLUDED.score, updated_at = now()""",
            {"user": user_id, "type": topic_type, "key": str(topic_key), "weight": weight,
             "half_life": half_life_days})


def learned_topics(cursor: psycopg.Cursor, user_id: UUID, half_life_days: float,
                   limit: Optional[int] = None) -> list[dict]:
    """The user's learned topics with decayed scores, highest first: {topic_type, topic_key, label, score}.
    Topics whose keyword, location or company no longer exists are left out."""
    cursor.execute(f"""
        SELECT t.topic_type, t.topic_key, {_DECAYED} AS score, COALESCE(k.label, l.name, c.name) AS label
        FROM {TABLE_NAMES['user_topic_interest']} AS t
        LEFT JOIN {TABLE_NAMES['keywords']} AS k ON t.topic_type = 'keyword' AND k.id::text = t.topic_key
        LEFT JOIN {TABLE_NAMES['locations']} AS l ON t.topic_type = 'location' AND l.code = t.topic_key
        LEFT JOIN {TABLE_NAMES['companies']} AS c ON t.topic_type = 'company' AND c.id::text = t.topic_key
        WHERE t.user_id = %(user)s AND COALESCE(k.label, l.name, c.name) IS NOT NULL
        ORDER BY score DESC, label, t.topic_type
        LIMIT %(limit)s""", {"user": user_id, "half_life": half_life_days, "limit": limit})
    return cursor.fetchall()


def forget_topic(cursor: psycopg.Cursor, user_id: UUID, topic_type: str, topic_key: str) -> bool:
    cursor.execute(f"""DELETE FROM {TABLE_NAMES['user_topic_interest']}
                       WHERE user_id = %s AND topic_type = %s AND topic_key = %s""",
                   (user_id, topic_type, topic_key))
    return cursor.rowcount > 0
