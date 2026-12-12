from psycopg import Cursor, Connection
from psycopg import errors
from psycopg.rows import dict_row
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
            
def replace_event_entities(cursor: Cursor, event: Event) -> None:
    """Make the stored locations and companies of the event exactly `event.locations` / `event.companies`."""
    with cursor.connection.transaction():
        cursor.execute(f"DELETE FROM {TABLE_NAMES['event_locations']} WHERE event_id = %s", (event.id,))
        cursor.execute(f"DELETE FROM {TABLE_NAMES['event_companies']} WHERE event_id = %s", (event.id,))
        if event.locations:
            cursor.executemany(f"INSERT INTO {TABLE_NAMES['event_locations']} (event_id, location_code) VALUES (%s, %s)",
                               [(event.id, code) for code in event.locations])
        if event.companies:
            cursor.executemany(f"INSERT INTO {TABLE_NAMES['event_companies']} (event_id, company_id) VALUES (%s, %s)",
                               [(event.id, company_id) for company_id in event.companies])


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
