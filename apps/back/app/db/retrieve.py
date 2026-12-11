"""Read helpers. They raise on DB errors; "nothing found" is an empty result, not None.

Queries are batched (`= ANY(%s)`) instead of one query per row, and select only the columns the caller uses:
article text and embeddings are not loaded for articles that are only context.
"""

from datetime import datetime
from logging import Logger
from typing import Iterable, Optional
from uuid import UUID

import psycopg
from psycopg.rows import dict_row

from ..domain import Article, Event, Keyword
from ..domain.entities import _parse_embedding
from .connect_db import DirectDatabase
from .schema import TABLE_FIELDS, TABLE_NAMES

# Article columns without the full text and the embedding (`embedded` is computed instead).
ARTICLE_CONTEXT_FIELDS = [f for f in TABLE_FIELDS["articles"] if f not in ("content", "embedding")]
KEYWORD_FIELDS = [f for f in TABLE_FIELDS["keywords"] if f != "embedding"]

# The keyword's ancestors and itself, root first, e.g. "Disaster > Floods". One subquery per row, no N+1.
_PATH_STR = (f"(SELECT string_agg(a.label, ' > ' ORDER BY nlevel(a.path)) FROM {TABLE_NAMES['keywords']} a "
             f"WHERE a.path @> k.path) AS path_str")
_KEYWORD_COLUMNS = ", ".join(f"k.{f}" for f in KEYWORD_FIELDS) + ", k.embedding IS NOT NULL AS embedded, " + _PATH_STR

# Nearest stored articles to a query vector. ORDER BY the distance expression against a parameter (not a
# joined column) so Postgres can use the HNSW index idx_articles_embedding.
SIMILAR_ARTICLES_SQL = f"""
    SELECT {", ".join(ARTICLE_CONTEXT_FIELDS)}, TRUE AS embedded, embedding <=> %(vector)s::vector AS distance
    FROM {TABLE_NAMES['articles']}
    WHERE embedding IS NOT NULL AND id <> %(id)s
    ORDER BY embedding <=> %(vector)s::vector
    LIMIT %(top_k)s
"""


def retrieve_leaves_keywords_from_db() -> dict[UUID, Keyword]:
    with DirectDatabase().connection() as conn:
        cursor = conn.cursor(row_factory=dict_row)
        cursor.execute(f"""SELECT {_KEYWORD_COLUMNS}
            FROM {TABLE_NAMES['keywords']} AS k
            WHERE NOT EXISTS (
                SELECT 1 FROM {TABLE_NAMES['keywords']} AS descendant
                WHERE k.path @> descendant.path AND k.path <> descendant.path
            )""")
        return {row['id']: Keyword(**row) for row in cursor.fetchall()}


def load_events(cursor: psycopg.Cursor, event_ids: Iterable[UUID], events_dict: dict) -> None:
    """Load events (with their article ids) that are not in events_dict yet. Two queries for any number."""
    missing = [i for i in set(event_ids) if i not in events_dict]
    if not missing:
        return
    cursor.execute(f"SELECT *, embedding IS NOT NULL AS embedded FROM {TABLE_NAMES['events']} WHERE id = ANY(%s)",
                   (missing,))
    for row in cursor.fetchall():
        events_dict[row['id']] = Event(**row)
    cursor.execute(f"""SELECT event_id, article_id FROM {TABLE_NAMES['event_article_relationships']}
                       WHERE event_id = ANY(%s)""", (missing,))
    for row in cursor.fetchall():
        events_dict[row['event_id']].article_ids.add(row['article_id'])
    not_found = [i for i in missing if i not in events_dict]
    if not_found:
        raise LookupError(f"Events not found: {not_found}")


def get_articles_events(
    cursor: psycopg.Cursor,
    articles: Iterable[Article],
    events_dict: dict,
    logger: Optional[Logger] = None,
) -> set[UUID]:
    """Load the events the articles belong to into events_dict, set each article's event_ids and add the article
    to its events. Returns all their event ids."""
    by_id = {a.id: a for a in articles}
    if not by_id:
        return set()
    cursor.execute(f"""SELECT article_id, event_id FROM {TABLE_NAMES['event_article_relationships']}
                       WHERE article_id = ANY(%s)""", (list(by_id),))
    links = cursor.fetchall()
    load_events(cursor, (row['event_id'] for row in links), events_dict)
    for article in by_id.values():
        article.event_ids = set()
    for row in links:
        article = by_id[row['article_id']]
        article.event_ids.add(row['event_id'])
        events_dict[row['event_id']].articles[article.id] = article
    if logger:
        logger.info(f"Retrieved {len(links)} event links for {len(by_id)} articles.")
    return {row['event_id'] for row in links}


def get_article_event(
    cursor: psycopg.Cursor,
    article: Article,
    events_dict: dict,
    logger: Optional[Logger] = None,
) -> set[UUID]:
    """Single-article form of get_articles_events."""
    return get_articles_events(cursor, [article], events_dict, logger=logger)


def get_similar_articles(
    cursor: psycopg.Cursor,
    article_id: UUID,
    articles_dict: dict[UUID, Article],
    threshold: float = 0.2,
    top_k: int = 5,
    logger: Optional[Logger] = None,
) -> list[UUID]:
    """Stored articles within cosine distance `threshold` of the article (at most top_k), added to articles_dict.
    The link is recorded both ways in `similar_article_ids`."""
    article = articles_dict[article_id]
    vector = article.embedding
    if vector is None:  # stored earlier; its embedding was not loaded into memory
        cursor.execute(f"SELECT embedding FROM {TABLE_NAMES['articles']} WHERE id = %s", (article_id,))
        row = cursor.fetchone()
        vector = row['embedding'] if row else None
    if vector is None:
        return []
    vector = [float(x) for x in _parse_embedding(vector)]  # from pgvector.Vector, numpy array, text or list

    cursor.execute(SIMILAR_ARTICLES_SQL, {"vector": vector, "id": article_id, "top_k": top_k})
    similar_ids = []
    for row in cursor.fetchall():
        if row.pop('distance') >= threshold:
            continue
        similar_id = row['id']
        similar_ids.append(similar_id)
        if similar_id not in articles_dict:
            articles_dict[similar_id] = Article(**row)
        articles_dict[similar_id].similar_article_ids.add(article_id)
    article.similar_article_ids.update(similar_ids)
    if logger:
        logger.info(f"Retrieved {len(similar_ids)} similar articles for article {article_id}.")
    return similar_ids


def get_event_keywords(
    cursor: psycopg.Cursor,
    event: Event,
    keywords_dict: dict[UUID, Keyword],
    logger: Optional[Logger] = None,
) -> list[UUID]:
    """The event's stored keywords (highest relevance first), added to keywords_dict and event.keywords."""
    cursor.execute(f"""
        SELECT {_KEYWORD_COLUMNS}, r.relevance_score
        FROM {TABLE_NAMES['event_keyword_relationships']} r
        JOIN {TABLE_NAMES['keywords']} k ON k.id = r.keyword_id
        WHERE r.event_id = %s
        ORDER BY r.relevance_score DESC
    """, (event.id,))
    keyword_ids = []
    for row in cursor.fetchall():
        relevance = row.pop('relevance_score')
        keyword = keywords_dict.setdefault(row['id'], Keyword(**row))
        event.keywords[keyword.id] = (keyword, relevance)
        keyword_ids.append(keyword.id)
    if logger:
        logger.info(f"Retrieved {len(keyword_ids)} keywords for event {event.id}.")
    return keyword_ids


def get_event_similar_keywords(
    cursor: psycopg.Cursor,
    event: Event,
    keywords_dict: dict[UUID, Keyword],
    threshold: Optional[float] = None,
    top_k: int = 5,
    logger: Optional[Logger] = None,
) -> list[UUID]:
    """The top_k keywords nearest to the event's embedding (optionally within `threshold`)."""
    if not event.embedding:
        if logger:
            logger.error(f"Event {event.id} has no embedding; no keyword candidates.")
        return []
    cursor.execute(f"""
        SELECT {_KEYWORD_COLUMNS}, k.embedding <=> %(vector)s::vector AS distance
        FROM {TABLE_NAMES['keywords']} k
        WHERE k.embedding IS NOT NULL
        ORDER BY k.embedding <=> %(vector)s::vector
        LIMIT %(top_k)s
    """, {"vector": [float(x) for x in _parse_embedding(event.embedding)], "top_k": top_k})
    keyword_ids = []
    for row in cursor.fetchall():
        if threshold is not None and row.pop('distance') >= threshold:
            continue
        row.pop('distance', None)
        keywords_dict.setdefault(row['id'], Keyword(**row))
        keyword_ids.append(row['id'])
    if logger:
        logger.info(f"Retrieved {len(keyword_ids)} similar keywords for event {event.id}.")
    return keyword_ids


def list_recent_events(cursor: psycopg.Cursor, limit: int = 20, since: Optional[datetime] = None) -> list[Event]:
    """Stored, summarized events, newest last-published first, with their articles and keywords."""
    cursor.execute(f"""
        SELECT id FROM {TABLE_NAMES['events']}
        WHERE summary IS NOT NULL AND importance_score IS NOT NULL
          AND published_at_range_start IS NOT NULL AND published_at_range_end IS NOT NULL
          AND (%(since)s::timestamptz IS NULL OR published_at_range_end >= %(since)s::timestamptz)
        ORDER BY published_at_range_end DESC, id
        LIMIT %(limit)s""", {"since": since, "limit": limit})
    ids = [row['id'] for row in cursor.fetchall()]
    events: dict[UUID, Event] = {}
    load_events(cursor, ids, events)
    article_ids = list({a for e in events.values() for a in e.article_ids})
    cursor.execute(f"""SELECT {", ".join(ARTICLE_CONTEXT_FIELDS)}, embedding IS NOT NULL AS embedded
                       FROM {TABLE_NAMES['articles']} WHERE id = ANY(%s)""", (article_ids,))
    articles = {row['id']: Article(**row) for row in cursor.fetchall()}
    keywords: dict[UUID, Keyword] = {}
    for event in events.values():
        event.articles = {i: articles[i] for i in sorted(event.article_ids, key=str) if i in articles}
        get_event_keywords(cursor, event, keywords)
    return [events[i] for i in ids]
