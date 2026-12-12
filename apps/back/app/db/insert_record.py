from psycopg import Connection, Cursor
from psycopg import errors
from psycopg.rows import dict_row
import uuid
from typing import Iterable, Optional
from logging import Logger

from ..domain import Article, Company, Event
from ..domain.companies import normalize_company_name
from .schema import TABLE_FIELDS
from ..db.schema import TABLE_NAMES

# Every helper runs its statement inside `connection.transaction()`. Inside a caller's transaction that is a
# SAVEPOINT, so a failed write rolls back only itself and the caller's transaction stays usable.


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


COMPANY_COLUMNS = "id, name, normalized_name, aliases, ticker"


def find_company(cursor: Cursor, name: str) -> Optional[Company]:
    """The company whose normalized name is `name`'s, else the one company with it as an alias, else None.
    Raises LookupError when several companies share the alias (upsert_company prevents that)."""
    normalized = normalize_company_name(name)
    if not normalized:
        return None
    cursor.execute(f"SELECT {COMPANY_COLUMNS} FROM {TABLE_NAMES['companies']} WHERE normalized_name = %s",
                   (normalized,))
    row = cursor.fetchone()
    if row:
        return Company(**row)
    cursor.execute(f"SELECT {COMPANY_COLUMNS} FROM {TABLE_NAMES['companies']} WHERE %s = ANY(normalized_aliases)",
                   (normalized,))
    rows = cursor.fetchall()
    if len(rows) > 1:
        raise LookupError(f"Company name {name!r} is an alias of {len(rows)} companies: "
                          f"{', '.join(r['name'] for r in rows)}")
    return Company(**rows[0]) if rows else None


def upsert_company(
    cursor: Cursor,
    name: str,
    aliases: Iterable[str] = (),
    ticker: Optional[str] = None,
    logger: Optional[Logger] = None,
) -> Company:
    """The company named `name` (by normalized name, then by alias), created if there is none.

    New aliases are added only when no other company owns them as a name or alias (otherwise logged and
    skipped), so an alias always resolves to one company. A ticker is set only when the company has none.
    Company writes are serialized by a transaction-level advisory lock; `cursor` needs a dict_row factory.
    Raises ValueError for a name with no letters or digits."""
    normalized = normalize_company_name(name)
    if not normalized:
        raise ValueError(f"Not a company name: {name!r}")
    ticker = (ticker or "").strip().upper() or None
    table = TABLE_NAMES['companies']
    with cursor.connection.transaction():
        cursor.execute("SELECT pg_advisory_xact_lock(hashtext('tellme.companies'))")
        company = find_company(cursor, name)
        if company is None:
            cursor.execute(f"INSERT INTO {table} (name, normalized_name, ticker) VALUES (%s, %s, %s) "
                           f"RETURNING {COMPANY_COLUMNS}", (name.strip(), normalized, ticker))
            company = Company(**cursor.fetchone())
        elif ticker and company.ticker and ticker != company.ticker and logger:
            logger.warning(f"Company {company.name!r} keeps ticker {company.ticker}; ignoring {ticker}.")

        cursor.execute(f"SELECT normalized_aliases FROM {table} WHERE id = %s", (company.id,))
        owned = set(cursor.fetchone()['normalized_aliases'])
        new_aliases, new_normalized = [], []
        for alias in aliases:
            alias_norm = normalize_company_name(alias)
            if not alias_norm or alias_norm == company.normalized_name or alias_norm in owned:
                continue
            cursor.execute(f"""SELECT name FROM {table} WHERE id <> %s
                               AND (normalized_name = %s OR %s = ANY(normalized_aliases))""",
                           (company.id, alias_norm, alias_norm))
            other = cursor.fetchone()
            if other:
                if logger:
                    logger.warning(f"Alias {alias!r} of {company.name!r} belongs to {other['name']!r}; skipped.")
                continue
            owned.add(alias_norm)
            new_aliases.append(alias.strip())
            new_normalized.append(alias_norm)

        if new_aliases or (ticker and not company.ticker):
            cursor.execute(f"""UPDATE {table}
                SET aliases = aliases || %s::text[], normalized_aliases = normalized_aliases || %s::text[],
                    ticker = COALESCE(ticker, %s), last_updated = now()
                WHERE id = %s RETURNING {COMPANY_COLUMNS}""", (new_aliases, new_normalized, ticker, company.id))
            company = Company(**cursor.fetchone())
    return company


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
