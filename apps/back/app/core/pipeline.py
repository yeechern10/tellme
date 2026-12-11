from fastapi import BackgroundTasks
from langchain_huggingface import HuggingFaceEmbeddings
from typing import Optional, Literal
from logging import Logger
from tqdm import tqdm
from uuid import UUID
from psycopg.rows import dict_row

from ..domain import Article, Event, Keyword
from ..llm.detect_event import TokenizerWrapper, group_articles_by_event, event_resolution, event_summary
from ..db.retrieve import get_article_event, get_event_keywords, get_similar_articles
from ..db.connect_db import connect_to_postgres
from ..db.update_record import mark_articles_discarded
from ..packages import collect_article_pipeline, get_logger
from ..llm.match_keyword import match_keywords_to_event
from .config import Settings


def _known_ids(refs, ref_map: dict, kind: str, logger: Logger) -> list:
    """Map refs from an LLM answer back to ids, logging and dropping refs the model invented."""
    ids = []
    for ref in refs:
        id_ = ref_map.get(ref)
        if id_ is None:
            logger.warning(f"LLM returned unknown {kind} ref {ref!r}; ignoring it.")
        else:
            ids.append(id_)
    return ids


def article_event_pipeline(
    settings: Settings,
    query_list: list[str], 
    time_range: Literal["pd", "pw", "pm", "py"],
    language: str,
    background_tasks: Optional[BackgroundTasks] = None,
    tokenizer: Optional[TokenizerWrapper] = None,
    embedding_model: Optional[HuggingFaceEmbeddings] = None,
    logger: Optional[Logger]=None,
    ) -> list[Event]:
    if logger is None:
        logger = get_logger(__name__, log_level=settings.LOG_LEVEL)
    
    ARTICLES_DICT : dict[UUID, Article] = {}
    EVENTS_DICT : dict[UUID, Event] = {}
    KEYWORDS_DICT : dict[UUID, Keyword] = {}
    logger.info("Pipeline started.")
    
    if not tokenizer:
        tokenizer = TokenizerWrapper(settings.EVENT_SUMMARY_AGENT_MODEL, settings.EVENT_SUMMARY_AGENT_SOURCE, logger)
    
    retrieved_article_dict = collect_article_pipeline(
        search_api=settings.SEARCH_API,
        search_api_key=settings.search_api_key.get_secret_value(),
        query_list=query_list,
        time_range=time_range,
        language=language,
        embedding_model=embedding_model,
        logger=logger
    )
    
    if not retrieved_article_dict:
        logger.warning("No articles retrieved from the search API.")
        return []
    
    ARTICLES_DICT.update(retrieved_article_dict)
    
    to_process_article_ids = set(retrieved_article_dict.keys())
    
    # generate ref_id_map for articles
    article_ref_id_map = {}
    for idx, article_id in enumerate(ARTICLES_DICT.keys(), start=1):
        ref = f"A_{idx}"
        article_ref_id_map[ref] = article_id
        ARTICLES_DICT[article_id].ref_id = ref

    existed_event_ids = set()
    same_batch_event_ids = set()
    
    logger.info("Collecting similar articles and related events from db.")
    with connect_to_postgres() as conn:
        cursor = conn.cursor( row_factory=dict_row )
        for article_id in to_process_article_ids:
            article = ARTICLES_DICT.get(article_id)
            if not article:
                logger.error(f"Article with ID {article_id} not found in ARTICLES_DICT.")
                continue
            # check if articles related with events
            existed_event_ids.update(get_article_event(cursor, article, EVENTS_DICT, logger=logger))

            # check if articles have similar articles in the database
            same_batch_event_ids.update(existed_event_ids)

            # get event from similar articles
            similar_article_ids = get_similar_articles(cursor, article_id, ARTICLES_DICT, threshold=0.2, top_k=5, logger=logger)
            
            if similar_article_ids:
                for similar_article_id in similar_article_ids:
                    # check if similar articles related with events
                    get_article_event(
                        cursor,
                        ARTICLES_DICT.get(similar_article_id),
                        EVENTS_DICT,
                        logger=logger
                    )

        # Existing events are returned even when their article group is skipped.
        # Load their keyword relationships so the API can serialize them fully.
        for event_id in existed_event_ids:
            event = EVENTS_DICT.get(event_id)
            if event:
                get_event_keywords(cursor, event, KEYWORDS_DICT, logger=logger)
    
    
    # generate ref and ref_id_map for events
    event_ref_id_map = {}
    for idx, event_id in enumerate(EVENTS_DICT.keys(), start=1):
        ref = f"E_{idx}"
        event_ref_id_map[ref] = event_id
        EVENTS_DICT[event_id].ref_id = ref
    
    # TODO: implement method to avoid exceed the context length limit of LLM, e.g. split the articles into multiple batches and process them separately
    
    logger.info("Starting articles grouping...")
    # group retrived articles
    group_result = group_articles_by_event(
        to_process_article_ids,
        articles_dict=ARTICLES_DICT,
        agent_model_name=settings.ARTICLE_EVENT_GROUPING_AGENT_MODEL,
        agent_model_source=settings.ARTICLE_EVENT_GROUPING_AGENT_SOURCE,
        agent_api_key=settings.article_event_grouping_api_key.get_secret_value(),
        agent_prompt_version=settings.ARTICLE_EVENT_GROUPING_AGENT_PROMPT_VERSION,
        agent_temperature=settings.AGENT_TEMPERATURE,
        agent_max_retries=settings.AGENT_MAX_RETRIES,
        background_tasks=background_tasks,
        judger_model_name=settings.ARTICLE_EVENT_GROUPING_JUDGER_MODEL,
        judger_model_source=settings.ARTICLE_EVENT_GROUPING_JUDGER_SOURCE,
        judger_api_key=settings.article_event_grouping_judger_api_key.get_secret_value(),
        judger_prompt_version=settings.ARTICLE_EVENT_GROUPING_JUDGER_PROMPT_VERSION,
        judger_max_retries=settings.JUDGER_MAX_RETRIES,
        judger_temperature=settings.JUDGER_TEMPERATURE,
        logger=logger
    )
    
    discarded_article_ids = set()
    for discarded_article in group_result.get('non_event_articles') or []:
        for article_id in _known_ids([discarded_article['article_ref']], article_ref_id_map, "article", logger):
            discarded_article_ids.add(article_id)
            ARTICLES_DICT[article_id].discarded = True
            ARTICLES_DICT[article_id].discarded_reason = discarded_article.get('reason', 'Unknown')
    if discarded_article_ids:
        with connect_to_postgres() as conn:
            mark_articles_discarded(conn, [ARTICLES_DICT[i] for i in discarded_article_ids], logger=logger)


    event_groups = []
    for event_group in group_result['event_groups']:
        group_article_ids = []
        
        for article_id in _known_ids(event_group['article_refs'], article_ref_id_map, "article", logger):
            if not ARTICLES_DICT[article_id].event_ids and article_id not in discarded_article_ids:
                # add article_id to group_article_ids only if it has no existing event_ids
                group_article_ids.append(article_id)
                
        if not group_article_ids:
            logger.debug(
                "Skipping event group %s because no eligible articles remain.",
                event_group["group_ref"],
            )
            continue
        
        # group_article_ids = [article_ref_id_map[ref] for ref in event_group['article_refs']]
        event_groups.append({
            "group_ref": event_group['group_ref'],
            "event_candidate_title": event_group['event_candidate_title'],
            "article_ids": group_article_ids,
            "grouping_evidence": event_group['grouping_evidence'],
            "confidence": event_group['confidence']
        })
    
    
    uncertainty_article_ids = set()
    if group_result.get('uncertain_articles'):
        uncertainty_article_ids.update(_known_ids(
            [a['article_ref'] for a in group_result['uncertain_articles']], article_ref_id_map, "article", logger))
                
    logger.info(f"Event grouping completed. {len(event_groups)} event groups, {len(discarded_article_ids)} non-event articles, {len(uncertainty_article_ids)} uncertain articles.")
    
    updated_event_ids = set()
    new_event_ids = set()
    
    # Event resolution, resolve events from articles with similar content and same batch articles
    logger.info("Starting event resolution...")
    for event_group in tqdm(event_groups, desc="Event Resolution"):
        grouped_artilce_ids = event_group['article_ids']

        # get similar articles for the group articles
        similar_article_ids = set()
        for article_id in event_group['article_ids']:
            similar_article_ids.update(ARTICLES_DICT[article_id].similar_article_ids)
        
        # get event_ids from similar articles
        similar_event_ids = set()
        for similar_article_id in similar_article_ids:
            similar_article = ARTICLES_DICT.get(similar_article_id)
            if similar_article:
                similar_event_ids.update(similar_article.event_ids)
        
        # TODO: implement method to avoid exceed the context length limit of LLM, e.g. split the articles into multiple batches and process them separately
        
        # event resolution
        resolution_result = event_resolution(
            grouped_article_ids=grouped_artilce_ids,
            similar_article_event_ids=similar_event_ids,
            same_batch_event_ids=same_batch_event_ids,
            group_ref=event_group['group_ref'],
            articles_dict=ARTICLES_DICT,
            events_dict=EVENTS_DICT,
            agent_model_name=settings.EVENT_RESOLUTION_AGENT_MODEL,
            agent_model_source=settings.EVENT_RESOLUTION_AGENT_SOURCE,
            agent_api_key=settings.event_resolution_api_key.get_secret_value(),
            agent_prompt_version=settings.EVENT_RESOLUTION_AGENT_PROMPT_VERSION,
            agent_max_retries=settings.AGENT_MAX_RETRIES,
            agent_temperature=settings.AGENT_TEMPERATURE,
            background_tasks=background_tasks,
            judger_model_name=settings.EVENT_RESOLUTION_JUDGER_MODEL,
            judger_model_source=settings.EVENT_RESOLUTION_JUDGER_SOURCE,
            judger_api_key=settings.event_resolution_judger_api_key.get_secret_value(),
            judger_prompt_version=settings.EVENT_RESOLUTION_JUDGER_PROMPT_VERSION,
            judger_max_retries=settings.JUDGER_MAX_RETRIES,
            judger_temperature=settings.JUDGER_TEMPERATURE,
            logger=logger
        )
        
        # update events_dict with new article_ids from match_candidate
        if resolution_result["match_candidate"]:
            for match in resolution_result["match_candidate"]:
                event_ref = match["event_ref"]
                event_id = event_ref_id_map.get(event_ref)
                if event_id is None:
                    logger.warning(f"LLM returned unknown event ref {event_ref!r}; ignoring the match.")
                    continue
                article_ids = _known_ids(match["article_refs"], article_ref_id_map, "article", logger)
                if article_ids:
                    updated_event_ids.add(event_id)
                    EVENTS_DICT[event_id].new_article_ids.update(article_ids)
                    
        # update events_dict with new article_ids from create_new
        if resolution_result["create_new"]:
            for new_event in resolution_result["create_new"]:
                article_ids = _known_ids(new_event["article_refs"], article_ref_id_map, "article", logger)
                if not article_ids:
                    continue
                new_event_id = f"new_event_{len(new_event_ids) + 1}"
                new_event_ids.add(new_event_id)
                
                EVENTS_DICT[new_event_id] = Event(**{
                    "title": new_event["event_title"],
                    "article_ids": set(article_ids),
                    "new_article_ids": set(article_ids),
                    "ref_id": new_event_id
                })
                
                event_ref_id_map[new_event_id] = new_event_id
                
                # add new_event_id to same_batch_event_ids to prevent creating same event for other groups in the same batch
                same_batch_event_ids.add(new_event_id)
        
        # update uncertainty_article_ids with new uncertain articles
        if resolution_result["uncertain_articles"]:
            uncertainty_article_ids.update(_known_ids(
                [a["article_ref"] for a in resolution_result["uncertain_articles"]], article_ref_id_map, "article", logger))
            
    # resolve uncertainty articles, if any
    # if uncertainty_article_ids:
    #     for article_id in uncertainty_article_ids:
    # TODO: implement uncertainty article resolution logic here
            
            
            
    # Event Summary Agent
    logger.info("Starting event summary...")
    for event_id in tqdm(updated_event_ids| new_event_ids, desc="Event Summary"):
        event_summary(
            event_id=event_id,
            event_dict=EVENTS_DICT,
            articles_dict=ARTICLES_DICT,
            agent_model_name=settings.EVENT_SUMMARY_AGENT_MODEL,
            agent_model_source=settings.EVENT_SUMMARY_AGENT_SOURCE,
            agent_api_key=settings.event_summary_api_key.get_secret_value(),
            agent_prompt_version=settings.EVENT_SUMMARY_AGENT_PROMPT_VERSION,
            max_output_tokens=settings.EVENT_SUMMARY_MAX_OUTPUT_TOKENS,
            agent_max_retries=settings.AGENT_MAX_RETRIES,
            agent_temperature=settings.AGENT_TEMPERATURE,
            background_tasks=background_tasks,
            tokenizer=tokenizer,
            judger_model_name=settings.EVENT_SUMMARY_JUDGER_MODEL,
            judger_model_source=settings.EVENT_SUMMARY_JUDGER_SOURCE,
            judger_api_key=settings.event_summary_judger_api_key.get_secret_value(),
            judger_prompt_version=settings.EVENT_SUMMARY_JUDGER_PROMPT_VERSION,
            judger_max_retries=settings.JUDGER_MAX_RETRIES,
            judger_temperature=settings.JUDGER_TEMPERATURE,
            embedding_model=embedding_model,
            logger=logger
        )

    logger.info("Event summary completed.")
    
    # Match keywords to events
    logger.info("Starting keyword matching to events...")
    for event_id in tqdm(updated_event_ids| new_event_ids, desc="Keyword Matching"):
        match_keywords_to_event(
            event_id=event_id,
            event_dict=EVENTS_DICT,
            keywords_dict=KEYWORDS_DICT,
            agent_model_name=settings.EVENT_KEYWORD_MATCHING_AGENT_MODEL,
            agent_model_source=settings.EVENT_KEYWORD_MATCHING_AGENT_SOURCE,
            agent_api_key=settings.event_keyword_matching_api_key.get_secret_value(),
            agent_prompt_version=settings.EVENT_KEYWORD_MATCHING_AGENT_PROMPT_VERSION,
            agent_max_retries=settings.AGENT_MAX_RETRIES,
            agent_temperature=settings.AGENT_TEMPERATURE,
            background_tasks=background_tasks,
            judger_model_name=settings.EVENT_KEYWORD_MATCHING_JUDGER_MODEL,
            judger_model_source=settings.EVENT_KEYWORD_MATCHING_JUDGER_SOURCE,
            judger_api_key=settings.event_keyword_matching_judger_api_key.get_secret_value(),
            judger_prompt_version=settings.EVENT_KEYWORD_MATCHING_JUDGER_PROMPT_VERSION,
            judger_max_retries=settings.JUDGER_MAX_RETRIES,
            judger_temperature=settings.JUDGER_TEMPERATURE,
            logger=logger
        )
    logger.info("Keyword matching to events completed.")
    
    # Return event
    event_output : list[Event] = []
    for event_id in existed_event_ids | updated_event_ids| new_event_ids:
        event = EVENTS_DICT.get(event_id)
        if event:
            if (
                event.id is not None
                and event.title
                and event.summary is not None
                and event.published_at_range is not None
                and event.importance_score is not None
            ):
                event_output.append(event)
            else:
                if logger:
                    logger.error(f"Event with ID {event_id} is missing required attributes.")
                    if event.id is None:
                        logger.error(f"Event with ID {event_id} has no id attribute.")
                    if not event.title:
                        logger.error(f"Event with ID {event_id} has no title attribute.")
                    if not event.summary:
                        logger.error(f"Event with ID {event_id} has no summary attribute.")
                    if event.published_at_range is None:
                        logger.error(f"Event with ID {event_id} has no published_at_range attribute.")
                    if event.importance_score is None:
                        logger.error(f"Event with ID {event_id} has no importance_score attribute.")

        else:
            if logger:
                logger.error(f"Event with ID {event_id} not found in EVENTS_DICT.")
    
    if logger:
        logger.info(f"Pipeline completed. {len(event_output)} events generated.")
    
    return event_output
    
        

    

