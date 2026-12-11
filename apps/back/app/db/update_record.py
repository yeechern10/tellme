from psycopg import Cursor, Connection
from psycopg import errors
from psycopg.rows import dict_row
import uuid
from typing import Optional
from logging import Logger

from ..domain import Article, Event
from .schema import TABLE_NAMES, TABLE_FIELDS

def update_articles_record(conn: Connection, article: Article, logger: Optional[Logger]=None):
    returning_fields = ", ".join(TABLE_FIELDS['articles'])
    
    try:
        with conn.transaction():
            cursor = conn.cursor(row_factory=dict_row)
            cursor.execute(
                f"""
                UPDATE {TABLE_NAMES['articles']} 
                SET 
                    title = %s,
                    link = %s,
                    snippet = %s,
                    published_at = %s,
                    source = %s,
                    article_language = %s,
                    article_type = %s,
                    content = %s,
                    content_status = %s,
                    content_error = %s,
                    embedding = COALESCE(%s::vector, embedding),
                    last_updated = NOW(),
                    discarded = %s,
                    discarded_reason = %s
                WHERE id = %s
                RETURNING {returning_fields}
                """,
                (
                    article.title,
                    article.link,
                    article.snippet,
                    article.published_at,
                    article.source,
                    article.article_language,
                    article.article_type,
                    article.content,
                    article.content_status,
                    article.content_error,
                    article.embedding,
                    article.discarded,
                    article.discarded_reason,
                    article.id
                )
            )
            return cursor.fetchone()
    except errors.IntegrityError as e:
        if logger:
            logger.error(f"Error occurred while updating articles record: {e}")
        return None
    except Exception as e:
        if logger:
            logger.error(f"Unexpected error occurred while updating articles record: {e}")
        return None
    
def update_event_summary(
    cursor: Cursor, 
    event: Event, 
    logger: Optional[Logger]=None
):
    returning_fields = ", ".join(TABLE_FIELDS['events'])
    
    try:
        cursor.execute(
            f"""
            UPDATE {TABLE_NAMES['events']} 
            SET 
                summary = %s,
                published_at_range_start = %s,
                published_at_range_end = %s,
                confidence_score = %s,
                importance_score = %s,
                embedding = %s,
                last_updated = NOW()
            WHERE id = %s
            RETURNING {returning_fields}
            """,
            (
                event.summary,
                event.published_at_range_start,
                event.published_at_range_end,
                event.confidence_score,
                event.importance_score,
                event.embedding,
                
                event.id
            )
        )
        return cursor.fetchone()
    except errors.IntegrityError as e:
        if logger:
            logger.error(f"Error occurred while updating event summary: {e}")
    except Exception as e:
        if logger:
            logger.error(f"Unexpected error occurred while updating event summary: {e}")
            
def update_event_keywords(
    cursor: Cursor,
    event_id: uuid.UUID,
    keyword_id: uuid.UUID,
    relevance_score: float,
    reason: Optional[str] = None,
    logger: Optional[Logger]=None
):
    try:
        cursor.execute(
            f"""
            UPDATE {TABLE_NAMES['event_keyword_relationships']} 
            SET 
                relevance_score = %s,
                reason = %s,
                last_updated = NOW()
            WHERE event_id = %s AND keyword_id = %s
            """,
            (
                relevance_score,
                reason,
                event_id,
                keyword_id
            )
        )
        if logger:
            logger.info(f"Updated relevance score for event {event_id} and keyword {keyword_id}.")
        
    except errors.IntegrityError as e:
        if logger:
            logger.error(f"Error occurred while updating event keywords: {e}")
    except Exception as e:
        if logger:
            logger.error(f"Unexpected error occurred while updating event keywords: {e}")


def mark_articles_discarded(conn: Connection, articles: list[Article], logger: Optional[Logger] = None) -> None:
    """Persist the grouping agent's non-event verdicts, so later runs skip these articles."""
    with conn.transaction():
        conn.cursor().executemany(
            f"""UPDATE {TABLE_NAMES['articles']}
                SET discarded = TRUE, discarded_reason = %s, last_updated = NOW()
                WHERE id = %s""",
            [(a.discarded_reason, a.id) for a in articles],
        )
    if logger:
        logger.info(f"Marked {len(articles)} article(s) as discarded.")
