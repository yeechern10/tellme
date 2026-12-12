"""Today: stored events matching a user's pinned and learned interests, ranked.

Weights: a pinned topic (a follow) is 1.0; a learned topic is 0.7 * score / the user's highest learned score.
An event's rank is the sum of its matched topics' weights times (0.5 + importance). Matching follows the feed's
rules: a keyword covers the keywords below it, a country covers its subdivisions, a subdivision only itself."""

from datetime import datetime
from typing import Optional
from uuid import UUID

import psycopg

from ..domain import Event
from .interests import learned_topics
from .retrieve import _LISTABLE, _events_with_details
from .schema import TABLE_NAMES

PINNED_WEIGHT = 1.0
LEARNED_WEIGHT = 0.7
DELIVERY_CLAIM_LEASE_MINUTES = 15  # a claimed, unsent delivery older than this may be retried


def user_topic_weights(cursor: psycopg.Cursor, user_id: UUID, half_life_days: float,
                       learned_limit: int) -> list[dict]:
    """{topic_type, topic_key, label, how: pinned|learned, weight} for the user's follows and top learned
    topics. A topic both followed and learned appears once, as pinned."""
    cursor.execute(f"""
        SELECT 'keyword' AS topic_type, k.id::text AS topic_key, k.label
        FROM {TABLE_NAMES['user_keywords']} AS uk JOIN {TABLE_NAMES['keywords']} AS k ON k.id = uk.keyword_id
        WHERE uk.user_id = %(u)s
        UNION ALL
        SELECT 'location', l.code, l.name
        FROM {TABLE_NAMES['user_locations']} AS ul JOIN {TABLE_NAMES['locations']} AS l ON l.code = ul.location_code
        WHERE ul.user_id = %(u)s
        UNION ALL
        SELECT 'company', c.id::text, c.name
        FROM {TABLE_NAMES['user_companies']} AS uc JOIN {TABLE_NAMES['companies']} AS c ON c.id = uc.company_id
        WHERE uc.user_id = %(u)s""", {"u": user_id})
    weights = [{**row, "how": "pinned", "weight": PINNED_WEIGHT} for row in cursor.fetchall()]
    pinned = {(w["topic_type"], w["topic_key"]) for w in weights}
    learned = learned_topics(cursor, user_id, half_life_days, limit=learned_limit) if learned_limit > 0 else []
    top = max((row["score"] for row in learned), default=0.0)
    if top > 0:
        weights += [{"topic_type": row["topic_type"], "topic_key": row["topic_key"], "label": row["label"],
                     "how": "learned", "weight": LEARNED_WEIGHT * row["score"] / top}
                    for row in learned
                    if row["score"] > 0 and (row["topic_type"], row["topic_key"]) not in pinned]
    return weights


def list_today_events(cursor: psycopg.Cursor, user_id: UUID, since: datetime, limit: int, half_life_days: float,
                      learned_limit: int, exclude_delivered_channel: Optional[str] = None,
                      ) -> list[tuple[Event, float, list[dict]]]:
    """(event, rank, matched_by) for listable events updated at or after `since`, best first. With
    `exclude_delivered_channel`, events already sent to the user on that channel, or claimed for sending within
    the claim lease, are left out."""
    weights = user_topic_weights(cursor, user_id, half_life_days, learned_limit)
    if not weights:
        return []
    cursor.execute(f"""
        WITH w AS (
            SELECT * FROM unnest(%(types)s::text[], %(keys)s::text[], %(labels)s::text[], %(hows)s::text[],
                                 %(weights)s::float8[]) AS w(type, key, label, how, weight)),
        matches AS (
            SELECT ekr.event_id, w.type, w.key, w.label, w.how, w.weight
            FROM w JOIN {TABLE_NAMES['keywords']} AS sub ON w.type = 'keyword' AND sub.id::text = w.key
            JOIN {TABLE_NAMES['keywords']} AS k ON k.path <@ sub.path
            JOIN {TABLE_NAMES['event_keyword_relationships']} AS ekr ON ekr.keyword_id = k.id
          UNION
            SELECT el.event_id, w.type, w.key, w.label, w.how, w.weight
            FROM w JOIN {TABLE_NAMES['locations']} AS l
                ON w.type = 'location' AND (l.code = w.key OR l.parent_code = w.key)
            JOIN {TABLE_NAMES['event_locations']} AS el ON el.location_code = l.code
          UNION
            SELECT ec.event_id, w.type, w.key, w.label, w.how, w.weight
            FROM w JOIN {TABLE_NAMES['event_companies']} AS ec ON w.type = 'company' AND ec.company_id::text = w.key)
        SELECT e.id, SUM(m.weight) * (0.5 + COALESCE(e.importance_score, 0)) AS rank,
               array_agg(m.type ORDER BY m.type, m.label, m.key) AS types,
               array_agg(m.label ORDER BY m.type, m.label, m.key) AS labels,
               array_agg(m.how ORDER BY m.type, m.label, m.key) AS hows
        FROM {TABLE_NAMES['events']} AS e JOIN matches AS m ON m.event_id = e.id
        WHERE {_LISTABLE} AND e.last_updated >= %(since)s
          AND (%(channel)s::text IS NULL OR NOT EXISTS (
                SELECT 1 FROM {TABLE_NAMES['event_deliveries']} AS d
                WHERE d.user_id = %(user)s AND d.event_id = e.id AND d.channel = %(channel)s::text
                  AND (d.status = 'sent'
                       OR d.claimed_at > now() - make_interval(mins => {DELIVERY_CLAIM_LEASE_MINUTES}))))
        GROUP BY e.id, e.importance_score, e.published_at_range_end
        ORDER BY rank DESC, e.published_at_range_end DESC, e.id
        LIMIT %(limit)s""",
        {"types": [w["topic_type"] for w in weights], "keys": [w["topic_key"] for w in weights],
         "labels": [w["label"] for w in weights], "hows": [w["how"] for w in weights],
         "weights": [w["weight"] for w in weights], "since": since, "channel": exclude_delivered_channel,
         "user": user_id, "limit": limit})
    rows = cursor.fetchall()
    events = _events_with_details(cursor, [row["id"] for row in rows])
    return [(event, row["rank"], [{"type": t, "label": label, "how": how}
                                  for t, label, how in zip(row["types"], row["labels"], row["hows"], strict=True)])
            for event, row in zip(events, rows, strict=True)]
