from psycopg import Connection, Cursor
from psycopg import errors
from psycopg.rows import dict_row
import uuid
from typing import Literal, Optional
from logging import Logger

from ..domain import Keyword, Article, Event
from .schema import TABLE_FIELDS
from ..db.schema import TABLE_NAMES

# Every helper runs its statement inside `connection.transaction()`. Inside a caller's transaction that is a
# SAVEPOINT, so a failed write rolls back only itself and the caller's transaction stays usable.


def insert_keyword_record(
    cursor: Cursor,
    keyword_label: str, 
    keyword_type: Literal["iptc_media_topic", "location", "custom"] | None = None,
    keyword_source_id: Optional[str] = None, 
    keyword_definition: Optional[str] = None, 
    keyword_synonyms: Optional[list] = None, 
    keyword_parent_id: Optional[uuid.UUID] = None,
    keyword_embedding: list[float] = None, 
    logger: Optional[Logger] = None
    ) -> Optional[Keyword]:
    """Insert a keyword, or return the stored one when its source_id already exists."""
    returning_fields = ", ".join(TABLE_FIELDS['keywords'])
    
    try:
        with cursor.connection.transaction():
            cursor.execute(f"""
                INSERT INTO {TABLE_NAMES['keywords']} 
                (source_id, label, definition, parent_id, synonyms, keyword_type, embedding)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (source_id) DO UPDATE SET source_id = EXCLUDED.source_id
                RETURNING {returning_fields}
            """, (
                keyword_source_id,
                keyword_label,
                keyword_definition,
                keyword_parent_id,
                keyword_synonyms,
                keyword_type,
                keyword_embedding
            ))
            result = cursor.fetchone()
        if result:
            result['embedded'] = True if result.pop('embedding') is not None else False
            return Keyword(**result)
        return None
    except errors.IntegrityError as e:
        if logger:
            logger.error(f"Integrity error inserting keyword {keyword_source_id} {keyword_label}: {e.diag.message_detail}")
        return None
            
def insert_event_keyword_relationship(
    cursor: Cursor,
    event_id: uuid.UUID,
    keyword_id: uuid.UUID,
    relevance_score: float,
    reason: Optional[str] = None,
    logger: Optional[Logger] = None
) -> bool:
    """Link a keyword to an event, or update the score and reason of an existing link."""
    try:
        with cursor.connection.transaction():
            cursor.execute(f"""
                INSERT INTO {TABLE_NAMES['event_keyword_relationships']} 
                (event_id, keyword_id, relevance_score, reason)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (event_id, keyword_id) DO UPDATE
                SET relevance_score = EXCLUDED.relevance_score, reason = EXCLUDED.reason, last_updated = NOW()
            """, (
                event_id,
                keyword_id,
                relevance_score,
                reason
            ))
        if logger:
            logger.info(f"Upserted event-keyword relationship for event {event_id} and keyword {keyword_id}.")
        return True
    except errors.Error as e:
        if logger:
            logger.error(f"Error linking keyword {keyword_id} to event {event_id}: {e}")
        return False

def insert_event_article_relationships(
    cursor: Cursor,
    event: Event,
    logger: Optional[Logger] = None
) -> bool:
    if not event.new_article_ids:
        if logger:
            logger.info(f"No new articles to insert for event {event.id}.")
        return True  # Nothing to insert, but not an error

    try:
        with cursor.connection.transaction():
            cursor.executemany(f"""
                INSERT INTO {TABLE_NAMES['event_article_relationships']} 
                (event_id, article_id)
                VALUES (%s, %s)
                ON CONFLICT (event_id, article_id) DO NOTHING
            """, [(event.id, article_id) for article_id in event.new_article_ids])
        return True
    except errors.Error as e:
        if logger:
            logger.error(f"Error inserting event-article relationships for event {event.id}: {e}")
        return False

def insert_articles_record(
    conn: Connection,
    article: Article,
    logger: Optional[Logger] = None
    ) -> tuple[Optional[Article], bool]:
    """Insert an article, or return the stored row when its link exists. Returns (article, inserted)."""
    returning_fields = ", ".join(TABLE_FIELDS['articles'])

    try:
        with conn.transaction():
            cursor = conn.cursor(row_factory=dict_row)
            cursor.execute(f"""
                INSERT INTO {TABLE_NAMES['articles']} 
                (title, link, snippet, published_at, source, article_language, 
                article_type, content, content_status, content_error
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (link) DO UPDATE SET link = EXCLUDED.link
                RETURNING {returning_fields}, (xmax = 0) AS inserted
            """, (
                article.title,
                article.link,
                article.snippet,
                article.published_at,
                article.source,
                article.article_language,
                article.article_type,
                article.content,
                article.content_status,
                article.content_error
            ))
            returned_article = cursor.fetchone()
    except errors.Error as e:
        if logger:
            logger.error(f"Error inserting article {article.link}: {e}")
        return None, False

    inserted = returned_article.pop('inserted')
    returned_article['embedded'] = True if returned_article.pop('embedding') is not None else False
    return Article(**returned_article), inserted


def insert_events_record(
    cursor: Cursor, 
    event: Event,
    logger: Optional[Logger]=None
    ):
    """Insert a new event and set event.id. Raises if the insert fails."""
    returning_fields = ", ".join(TABLE_FIELDS['events'])
    cursor.execute(f"""
        INSERT INTO {TABLE_NAMES['events']} 
        (title, summary, published_at_range_start, 
        published_at_range_end, confidence_score,
        importance_score, embedding)
        VALUES (%s, %s, %s, %s, %s, %s, %s)
        RETURNING {returning_fields}
    """, (
        event.title,
        event.summary,
        event.published_at_range_start,
        event.published_at_range_end,
        event.confidence_score,
        event.importance_score,
        event.embedding
    ))
    returned_event = cursor.fetchone()
    event.id = returned_event['id']
    return Event(**returned_event), True
