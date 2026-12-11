import psycopg
from psycopg.rows import dict_row
from uuid import UUID
from typing import Optional
from logging import Logger

from .schema import TABLE_FIELDS
from ..domain import Article, Event, Keyword

from ..db.connect_db import connect_to_postgres
from ..db.schema import TABLE_NAMES



def retrieve_leaves_keywords_from_db() -> dict[UUID, Keyword]:
    with connect_to_postgres() as conn:
        cursor = conn.cursor(row_factory=dict_row)
        cursor.execute(f'''SELECT *
        FROM {TABLE_NAMES['keywords']} AS leaf
        WHERE NOT EXISTS (
            SELECT 1
            FROM {TABLE_NAMES['keywords']} AS descendant
            WHERE leaf.path @> descendant.path
            AND leaf.path <> descendant.path
        );''')
        keywords = cursor.fetchall()
        keyword_dict = {}
        for row in keywords:
            keyword_dict[row['id']] = Keyword(**row)
    return keyword_dict

def get_event_with_event_id(cursor: psycopg.Cursor, event_id: UUID) -> Event:
    """Load an event and its article ids. Raises LookupError if it does not exist."""
    cursor.execute(f"""SELECT * FROM {TABLE_NAMES['events']} WHERE id = %s""", (event_id,))
    row = cursor.fetchone()
    if row is None:
        raise LookupError(f"Event {event_id} not found")
    row['embedded'] = row['embedding'] is not None
    event = Event(**row)

    cursor.execute(f"""SELECT article_id
                    FROM {TABLE_NAMES['event_article_relationships']}
                    WHERE event_id = %s""", (event_id,))
    event.article_ids = {r['article_id'] for r in cursor.fetchall()}
    return event

def get_article_event(
    cursor: psycopg.Cursor, 
    article: Article,
    events_dict: dict[UUID, Event],
    logger: Optional[Logger] = None
    ) -> set[UUID]:
    """Load the events an article belongs to into events_dict and return their ids. DB errors propagate."""
    cursor.execute(f"""SELECT event_id 
                   FROM {TABLE_NAMES['event_article_relationships']} 
                   WHERE article_id = %s""", (article.id,))
    event_ids = {row['event_id'] for row in cursor.fetchall()}
    if logger:
        logger.info(f"Retrieved {len(event_ids)} events for article {article.id}.")
    article.event_ids = event_ids

    for event_id in event_ids:
        if event_id in events_dict:
            events_dict[event_id].articles[article.id] = article
            continue
        event = get_event_with_event_id(cursor, event_id)
        event.articles[article.id] = article
        events_dict[event.id] = event
    return event_ids

def get_similar_articles(
    cursor: psycopg.Cursor,
    article_id: UUID, 
    articles_dict: dict[UUID, Article], 
    threshold: float = 0.2, 
    top_k: int = 5,
    logger: Optional[Logger] = None
) -> Optional[list[UUID]]:
    returning_fields_with_ref = ", ".join(["a."+field for field in TABLE_FIELDS['articles']])
    returning_fields = ", ".join(TABLE_FIELDS['articles'])
    
    article = articles_dict.get(article_id)
    if not article:
        if logger:
            logger.error(f"Article with ID {article_id} not found in articles_dict.")
        return None
    if logger:
        logger.info(f"Retrieving similar articles for article {article_id} with threshold {threshold} and top_k {top_k}.")
    
    cursor.execute(f"""
        WITH target AS (
            SELECT embedding
            FROM {TABLE_NAMES['articles']}
            WHERE id = %s
        ),
        top_k AS (
            SELECT {returning_fields_with_ref}, a.embedding <=> t.embedding AS distance
            FROM {TABLE_NAMES['articles']} a
            CROSS JOIN target t
            WHERE a.embedding IS NOT NULL
            AND a.id <> %s
            ORDER BY distance 
            LIMIT %s
        )
        SELECT {returning_fields} FROM top_k
        WHERE distance < %s
    """, (article.id, article.id, top_k, threshold))
    
    results = cursor.fetchall()
    
    if not results:
        if logger:
            logger.info(f"No similar articles found for article {article.id}.")
        return None
    
    if logger:
        logger.info(f"Retrieved {len(results)} similar articles for article {article.id}.")

    for row in results:
        row['embedded'] = True if row['embedding'] is not None else False
     
    similar_article_ids = []
    for row in results:
        id = row['id']
        similar_article_ids.append(id)
        if id not in articles_dict:
            articles_dict[id] = Article(**row)
        else:
            articles_dict[id].similar_article_ids.add(article_id)  # Add the original article ID to the similar article's similar_article_ids set

    article.similar_article_ids.update(similar_article_ids)
            
    return similar_article_ids  # Return the list of similar article IDs

def get_keyword_with_keyword_id(cursor: psycopg.Cursor, keyword_id: str):
    cursor.execute(f"""SELECT * 
                   FROM {TABLE_NAMES['keywords']} 
                   WHERE id = %s""", (keyword_id,)
                   )
    keyword = cursor.fetchone()
    keyword['embedded'] = True if keyword['embedding'] is not None else False
    
    keyword['path_str'] = path_id_to_label(cursor, keyword['path']) if keyword['path'] else None
    
    keyword = Keyword(**keyword)
    
    return keyword

def path_id_to_label(cursor: psycopg.Cursor, path: str) -> Optional[str]:
    path = path.replace('_', '-')  # Replace underscores with hyphens
    path_ids = path.split('.')
    labels = []
    for id in path_ids:
        try:
            uuid_obj = UUID(id)
        except ValueError:
            return None  # If the ID is not a valid UUID, return None
        
        cursor.execute(f"""SELECT label FROM {TABLE_NAMES['keywords']} WHERE id = %s""", (uuid_obj,))
        result = cursor.fetchone()
        if result:
            labels.append(result['label'])
        else:
            return None  # If any ID in the path does not exist, return None
    return ' > '.join(labels)

def get_event_keywords(
    cursor: psycopg.Cursor,
    event: Event,
    keywords_dict: dict[UUID, Keyword],
    logger: Optional[Logger] = None
) -> Optional[list[UUID]]:
    
    cursor.execute(f"""
        SELECT keyword_id, relevance_score
        FROM {TABLE_NAMES['event_keyword_relationships']} 
        WHERE event_id = %s
        ORDER BY relevance_score DESC
    """,
    (event.id, )
    )
    
    results = cursor.fetchall()
    
    if logger:
        logger.info(f"Retrieved {len(results)} keywords for event {event.id}.")
    
    if not results:
        return []
     
    keyword_ids = []
    for row in results:
        id = row['keyword_id']
        keyword_ids.append(id)
        if id not in keywords_dict:
            keyword = get_keyword_with_keyword_id(cursor, id)
            if keyword:
                keywords_dict[id] = keyword
        
        event.keywords[id] = (keywords_dict[id], row['relevance_score'])  # Store the keyword and its relevance score in the event's keywords dictionary
    
    
    return keyword_ids  # Return the list of keyword IDs

def get_event_similar_keywords(
    cursor: psycopg.Cursor,
    event: Event, 
    keywords_dict: dict[UUID, Keyword],
    threshold: Optional[float] = None, 
    top_k: int = 5,
    logger: Optional[Logger] = None
) -> Optional[list[UUID]]:
    
    returning_fields_with_ref = ", ".join(["k."+field for field in TABLE_FIELDS['keywords']])
    
    event_embedding = event.embedding
    if not event_embedding:
        if event.embedded is True:
            if logger:
                logger.error(f"Event with ID {event.id} has embedded set to True but embedding is None.")
        
        if logger:
            logger.error(f"Event with ID {event.id} does not have an embedding.")
        return None

    
    if threshold:
        cursor.execute(f"""
            with top_k AS (
                SELECT {returning_fields_with_ref}, k.embedding <=> %s::vector AS distance
                FROM {TABLE_NAMES['keywords']} k
                WHERE k.embedding IS NOT NULL
                ORDER BY distance
                LIMIT %s
            )
            SELECT * FROM top_k WHERE distance < %s
        """, (event_embedding, top_k, threshold))
    else:
        cursor.execute(f"""
            SELECT {returning_fields_with_ref}, k.embedding <=> %s::vector AS distance
            FROM {TABLE_NAMES['keywords']} k
            WHERE k.embedding IS NOT NULL
            ORDER BY distance
            LIMIT %s
        """, (event_embedding, top_k))
    
    results = cursor.fetchall()
    
    if logger:
        logger.info(f"Retrieved {len(results)} similar keywords for event {event.id}.")
    
    if not results:
        return None
         
    similar_keyword_ids = []
    for row in results:
        id = row['id']
        row['path_str'] = path_id_to_label(cursor, row['path']) if row['path'] else None
        row['embedded'] = True if row['embedding'] is not None else False

        
        if id not in keywords_dict:
            keywords_dict[id] = Keyword(**row)
            
        similar_keyword_ids.append(id)

    
        
    return similar_keyword_ids  # Return the list of similar keyword IDs
