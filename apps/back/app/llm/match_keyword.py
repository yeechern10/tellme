"""Step 6: tag each stored event with IPTC keywords chosen from embedding-similar candidates."""

from logging import Logger
from typing import Optional
from uuid import UUID

from fastapi import BackgroundTasks
from langfuse import observe
from psycopg.rows import dict_row

from ..db.connect_db import connect_to_postgres
from ..db.insert_record import insert_event_keyword_relationship
from ..db.retrieve import get_event_keywords, get_event_similar_keywords
from ..domain import Event, Keyword
from ..packages import get_logger
from .agent_runner import AgentStep, run_agent, to_json


@observe(name="match_keywords_to_event")
def match_keywords_to_event(
    event_id: UUID | str,
    event_dict: dict[UUID | str, Event],
    keywords_dict: dict[UUID, Keyword],
    step: AgentStep,
    background_tasks: Optional[BackgroundTasks] = None,
    logger: Optional[Logger] = None,
):
    if logger is None:
        logger = get_logger(__name__)

    event = event_dict.get(event_id)
    if not event:
        logger.error(f"Event with ID {event_id} not found in event_dict.")
        return None
    if event.id is None:
        logger.warning(f"Event {event.ref_id} was not stored; skipping keyword matching.")
        return None

    with connect_to_postgres() as conn:
        cursor = conn.cursor(row_factory=dict_row)
        # get keywords related to the event
        related_keyword_ids = get_event_keywords(
            cursor=cursor,
            event=event,
            keywords_dict=keywords_dict,
            logger=logger
        )


        # get similar keywords via vector search
        similar_keyword_ids = get_event_similar_keywords(
            cursor=cursor,
            event=event,
            keywords_dict=keywords_dict,
            top_k=5,
            logger=logger
        )
    
    related_keyword_ids = related_keyword_ids or []
    keyword_ids = set(related_keyword_ids) | set(similar_keyword_ids or [])
    
    # assign reference IDs to keywords and create a mapping from reference ID to keyword ID
    keyword_ref_id_map = {}
    for i , keyword_id in enumerate(keyword_ids):
        ref = f"K_{i+1}"
        keyword = keywords_dict.get(keyword_id)
        keyword.ref_id = ref  # Assign a reference ID to each keyword
        keyword_ref_id_map[ref] = keyword_id  # Map keyword ID to reference ID
    
    if logger:
        logger.debug(f"Event {event.id} has keyworeds {keyword_ref_id_map.keys()}.")

    content = {
        "event":{
            "event_title": event.title,
            "event_summary": event.summary,
        },
        "candidate_keywords": []
    }
    
    for keyword_id in keyword_ids:
        keyword = keywords_dict.get(keyword_id)
        if keyword:
            content["candidate_keywords"].append({
                "keyword_ref": keyword.ref_id,
                "label": keyword.label,
                "definition": keyword.definition,
                "path": keyword.path_str,
            })

    if logger:
        logger.info(f"Matching keywords for event {event.id} with {len(keyword_ids)} candidate keywords.")
    
    validated = run_agent(step, to_json(content), score_ref=event.ref_id, background_tasks=background_tasks,
                          logger=logger)

    results = validated.model_dump().get("keyword_matches", [])
    if not results:
        if logger:
            logger.warning(f"No keyword matches found for event {event.id}.")
        return None
    
    with (
        connect_to_postgres() as conn,
        conn.transaction()
    ):
        cursor = conn.cursor(row_factory=dict_row)
        for result in results:
            ref_id = result.get("keyword_ref")
            if ref_id not in keyword_ref_id_map:
                logger.warning(f"LLM returned unknown keyword ref {ref_id!r} for event {event.ref_id}; ignoring it.")
                continue
            
            keyword_id = keyword_ref_id_map[ref_id]

            event.keywords[keyword_id] = (keywords_dict[keyword_id], result.get("relevance_score", 0.0))
            
            # Upsert: updates the score and reason of keywords already linked on an earlier run.
            insert_event_keyword_relationship(
                cursor=cursor,
                event_id=event.id,
                keyword_id=keyword_id,
                relevance_score=result.get("relevance_score", 0.0),
                reason=result.get("reason", None),
                logger=logger
            )

            if logger:
                logger.debug(f"Matched keyword {keyword_id} to event {event.id} with relevance score {result.get('relevance_score', 0.0)}.")
    
