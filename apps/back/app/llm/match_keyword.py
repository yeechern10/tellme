from logging import Logger
from langchain.messages import SystemMessage, HumanMessage
from psycopg.rows import dict_row
from uuid import UUID
import json
from langfuse import observe
from fastapi import BackgroundTasks
from langfuse import get_client

from ..db.connect_db import connect_to_postgres
from ..db.update_record import update_event_keywords
from ..db.insert_record import insert_event_keyword_relationship
from ..packages import get_logger
from ..domain import Event, Keyword
from ..db.retrieve import get_event_keywords, get_event_similar_keywords
from ..llm.prompts import get_prompt
from ..llm.outputs import EventKeywordMatchingAgentResult, EventKeywordMatchingJudgerResult, SimpleJudgerResult
from ..packages import raw_message_json, get_llm_client, get_structured_output_client
from ..llm.invoke import invoke_with_retries
from ..llm.evaluation.llm_judger import score_agent_output
from ..packages.observability import get_langfuse_callback_for_current_span

@observe(name="match_keywords_to_event")
def match_keywords_to_event (
    event_id: UUID,
    event_dict: dict[UUID, Event],
    keywords_dict: dict[UUID, Keyword],
    agent_model_name: str,
    agent_model_source: str,
    agent_api_key: str,
    agent_prompt_version: str,
    agent_max_retries: int = 5,
    agent_temperature: float = 0.2,
    background_tasks = None,
    judger_model_name: str = None,
    judger_model_source: str = None,
    judger_api_key: str = None,
    judger_prompt_version: str = None,
    judger_max_retries: int = 5,
    judger_temperature: float = 0.2,
    logger: Logger = None
):
    if logger is None:
        logger = get_logger(__name__)
    
    event = event_dict.get(event_id)
    if not event:
        logger.error(f"Event with ID {event_id} not found in event_dict.")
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
    
    keyword_ids = set(related_keyword_ids or []) | set(similar_keyword_ids or [])
    
    # assign reference IDs to keywords and create a mapping from reference ID to keyword ID
    keyword_ref_id_map = {}
    for i , keyword_id in enumerate(keyword_ids):
        ref = f"K_{i+1}"
        keyword = keywords_dict.get(keyword_id)
        keyword.ref_id = ref  # Assign a reference ID to each keyword
        keyword_ref_id_map[ref] = keyword_id  # Map keyword ID to reference ID
    
    if logger:
        logger.debug(f"Event {event.id} has keyworeds {keyword_ref_id_map.keys()}.")

    sys_prompt = get_prompt("event_keyword_matching_agent", version=agent_prompt_version)
    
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
    
    llm_client = get_llm_client(
        model_source=agent_model_source,
        model_name=agent_model_name,
        api_key=agent_api_key,
        temperature=agent_temperature,
        reasoning=False,
        logger=logger
    )
    
    llm_client = get_structured_output_client(llm_client, agent_model_source, EventKeywordMatchingAgentResult)
    
    get_client().update_current_span(
        metadata={
            "model_name": agent_model_name,
            "model_source": agent_model_source,
            "prompt_version": agent_prompt_version,
            "temperature": agent_temperature
        }
    )
    
    messages = [
        SystemMessage(content=sys_prompt),
        HumanMessage(content=json.dumps(content))
    ]
    
    
    callback_handler = get_langfuse_callback_for_current_span()
    validated, complete_attempts = invoke_with_retries(
        llm_client=llm_client,
        messages=messages,
        parse_fn=EventKeywordMatchingAgentResult.model_validate_json,
        max_retries=agent_max_retries,
        callback_handler=callback_handler,
        logger=logger
    )
    
    get_client().create_score(
        trace_id=get_client().get_current_trace_id(),
        observation_id=get_client().get_current_observation_id(),
        name="total_attempts",
        value=complete_attempts,
        data_type="NUMERIC",
        score_id=f"{get_client().get_current_trace_id()}-match_keyword_attempts",
        metadata={"final_status": "success", "total_attempts": complete_attempts, "model_name": agent_model_name, "model_source": agent_model_source, "prompt_version": agent_prompt_version, "temperature": agent_temperature}
    )
    
    if background_tasks and judger_model_name and judger_model_source:
        background_tasks.add_task(
            score_agent_output,
            agent_input=json.dumps(content),
            agent_output=validated.model_dump_json(),
            agent_model_name=agent_model_name,
            agent_model_source=agent_model_source,
            agent_prompt_version=agent_prompt_version,
            agent_temperature=agent_temperature,
            trace_id=get_client().get_current_trace_id(),
            observation_id=get_client().get_current_observation_id(),
            judger_name="event_keyword_matching_judger",
            # output_schema=EventKeywordMatchingJudgerResult,
            output_schema=SimpleJudgerResult,
            model_name=judger_model_name,
            model_source=judger_model_source,
            api_key=judger_api_key,
            judger_model_name=judger_model_name,
            judger_model_source=judger_model_source,
            judger_prompt_version=judger_prompt_version,
            judger_temperature=judger_temperature,
            max_retries=judger_max_retries,
            logger=logger
        )
    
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
            if not ref_id in keyword_ref_id_map:
                if logger:
                    logger.warning(f"Reference ID {ref_id} not found in mapping for event {event.id}.")
                    continue
            
            keyword_id = keyword_ref_id_map[ref_id]

            event.keywords[keyword_id] = (keywords_dict[keyword_id], result.get("relevance_score", 0.0))
            
            if  keyword_id in related_keyword_ids:
                # Update the relevance score for keywords that are already related to the database
                update_event_keywords(
                    cursor=cursor,
                    event_id=event.id,
                    keyword_id=keyword_id,
                    relevance_score=result.get("relevance_score", 0.0),
                    reason=result.get("reason", None),
                    logger=logger
                )
            else:
                # Insert new keyword-event relationship for keywords that are not yet related to the database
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
    
