from fastapi import BackgroundTasks
from langchain_huggingface import HuggingFaceEmbeddings
import pandas as pd
from typing import Optional, Literal
from logging import Logger, INFO, DEBUG
from tqdm import tqdm
from uuid import UUID
from psycopg.rows import dict_row

from ..domain import Article, Event, Keyword
from ..llm.detect_event import TokenizerWrapper, group_articles_by_event, event_resolution, event_summary
from ..db.retrieve import get_article_event, get_similar_articles
from ..db.connect_db import connect_to_postgres
from ..packages import collect_article_pipeline, get_logger
from ..llm.match_keyword import match_keywords_to_event


def article_event_pipeline(
    search_api:str,
    search_api_key: str,
    query_list: list[str], 
    time_range: Literal["pd", "pw", "pm", "py"],
    language: str,
    article_event_grouping_model: str,
    article_event_grouping_model_source: str,
    article_event_grouping_agent_prompt_version: str,
    article_event_grouping_model_api_key: str,
    event_resolution_model: str,
    event_resolution_model_source: str,
    event_resolution_agent_prompt_version: str,
    event_resolution_model_api_key: str,
    event_summary_model: str,
    event_summary_model_source: str,
    event_summary_agent_prompt_version: str,
    event_summary_model_api_key: str,
    event_summary_max_output_tokens: int,
    event_keyword_matching_model: str,
    event_keyword_matching_model_source: str,
    event_keyword_matching_agent_prompt_version: str,
    event_keyword_matching_model_api_key: str,
    agent_temperature: float = 0.2,
    agent_max_retries: int = 5,
    log_level: int = INFO,
    background_tasks: Optional[BackgroundTasks] = None,
    tokenizer: Optional[TokenizerWrapper] = None,
    article_event_grouping_judger_model: Optional[str] = None,
    article_event_grouping_judger_model_source: Optional[str] = None,
    article_event_grouping_judger_api_key: Optional[str] = None,
    article_event_grouping_judger_prompt_version: Optional[str] = None,
    event_resolution_judger_model: Optional[str] = None,
    event_resolution_judger_model_source: Optional[str] = None,
    event_resolution_judger_api_key: Optional[str] = None,
    event_resolution_judger_prompt_version: Optional[str] = None,
    event_summary_judger_model: Optional[str] = None,
    event_summary_judger_model_source: Optional[str] = None,
    event_summary_judger_api_key: Optional[str] = None,
    event_summary_judger_prompt_version: Optional[str] = None,
    event_keyword_matching_judger_model: Optional[str] = None,
    event_keyword_matching_judger_model_source: Optional[str] = None,
    event_keyword_matching_judger_api_key: Optional[str] = None,
    event_keyword_matching_judger_prompt_version: Optional[str] = None,
    judger_temperature: float = 0.2,
    judger_max_retries: int = 5,
    embedding_model: Optional[HuggingFaceEmbeddings] = None,
    logger: Optional[Logger]=None,
    ) -> list[Event]:
    if logger is None:
        logger = get_logger(__name__, log_level=log_level)
    
    ARTICLES_DICT : dict[UUID, Article] = {}
    EVENTS_DICT : dict[UUID, Event] = {}
    KEYWORDS_DICT : dict[UUID, Keyword] = {}
    print(f'pipeline started')
    
    if not tokenizer:
        tokenizer = TokenizerWrapper(event_summary_model, event_summary_model_source, logger)
    
    retrieved_article_dict = collect_article_pipeline(
        search_api=search_api,
        search_api_key=search_api_key,
        query_list=query_list,
        time_range=time_range,
        language=language,
        embedding_model=embedding_model,
        logger=logger
    )
    
    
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
    
    logger.info(f"Collecting similar articles and related events from db.")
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
        agent_model_name =article_event_grouping_model,
        agent_model_source=article_event_grouping_model_source,
        agent_api_key=article_event_grouping_model_api_key,
        agent_prompt_version=article_event_grouping_agent_prompt_version,
        agent_temperature= agent_temperature,
        agent_max_retries=agent_max_retries,
        background_tasks=background_tasks,
        judger_model_name=article_event_grouping_judger_model,
        judger_model_source=article_event_grouping_judger_model_source,
        judger_api_key=article_event_grouping_judger_api_key,
        judger_prompt_version=article_event_grouping_judger_prompt_version,
        judger_max_retries=judger_max_retries,
        judger_temperature= judger_temperature,
        logger=logger
    )
    
    discarded_article_ids = set()
    if group_result.get('non_event_articles'):
        for discarded_article in group_result['non_event_articles']:
            article_id = article_ref_id_map.get(discarded_article['article_ref'])
            if article_id:
                discarded_article_ids.add(article_id)
                ARTICLES_DICT[article_id].discarded = True
                ARTICLES_DICT[article_id].discarded_reason = discarded_article.get('reason', 'Unknown')


    event_groups = []
    for event_group in group_result['event_groups']:
        group_article_ids = []
        
        for ref in event_group['article_refs']:
            article_id = article_ref_id_map.get(ref)
            if article_id and not ARTICLES_DICT.get(article_id).event_ids and article_id not in discarded_article_ids:
                # add article_id to group_article_ids only if it has no existing event_ids
                group_article_ids.append(article_id)
                
        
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
        uncertainty_article_ids.update([article_ref_id_map[article['article_ref']] for article in group_result['uncertain_articles']])
                
    logger.info(f"Event grouping completed. {len(event_groups)} event groups, {len(group_result.get('discarded_articles',[]))} non-event articles, {len(uncertainty_article_ids)} uncertain articles.")
    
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
            articles_dict=ARTICLES_DICT,
            events_dict=EVENTS_DICT,
            agent_model_name=event_resolution_model,
            agent_model_source=event_resolution_model_source,
            agent_api_key=event_resolution_model_api_key,
            agent_prompt_version=event_resolution_agent_prompt_version,
            agent_max_retries=agent_max_retries,
            agent_temperature=agent_temperature,
            background_tasks=background_tasks,
            judger_model_name=event_resolution_judger_model,
            judger_model_source=event_resolution_judger_model_source,
            judger_api_key=event_resolution_judger_api_key,
            judger_prompt_version=event_resolution_judger_prompt_version,
            judger_max_retries=judger_max_retries,
            judger_temperature=judger_temperature,
            logger=logger
        )
        
        # update events_dict with new article_ids from match_candidate
        if resolution_result["match_candidate"]:
            for match in resolution_result["match_candidate"]:
                event_ref = match["event_ref"]
                event_id = event_ref_id_map.get(event_ref)
                if event_id:
                    updated_event_ids.add(event_id)
                    EVENTS_DICT[event_id].new_article_ids.update([article_ref_id_map[ref] for ref in match["article_refs"]])
                    
        # update events_dict with new article_ids from create_new
        if resolution_result["create_new"]:
            for new_event in resolution_result["create_new"]:
                new_event_id = f"new_event_{len(new_event_ids) + 1}"
                new_event_ids.add(new_event_id)
                
                EVENTS_DICT[new_event_id] = Event(**{
                    "title": new_event["event_title"],
                    "article_ids": set([article_ref_id_map[ref] for ref in new_event["article_refs"]]),
                    "new_article_ids": set( [article_ref_id_map[ref] for ref in new_event["article_refs"]] ),
                    "ref_id": new_event_id
                })
                
                event_ref_id_map[new_event_id] = new_event_id
                
                # add new_event_id to same_batch_event_ids to prevent creating same event for other groups in the same batch
                same_batch_event_ids.add(new_event_id)
        
        # update uncertainty_article_ids with new uncertain articles
        if resolution_result["uncertain_articles"]:
            uncertainty_article_ids.update([article_ref_id_map[article["article_ref"]] for article in resolution_result["uncertain_articles"]])
            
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
            agent_model_name=event_summary_model,
            agent_model_source=event_summary_model_source,
            agent_api_key=event_summary_model_api_key,
            agent_prompt_version=event_summary_agent_prompt_version,
            max_output_tokens=event_summary_max_output_tokens,
            agent_max_retries=agent_max_retries,
            agent_temperature=agent_temperature,
            background_tasks=background_tasks,
            tokenizer=tokenizer,
            judger_model_name=event_summary_judger_model,
            judger_model_source=event_summary_judger_model_source,
            judger_api_key=event_summary_judger_api_key,
            judger_prompt_version=event_summary_judger_prompt_version,
            judger_max_retries=judger_max_retries,
            judger_temperature=judger_temperature,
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
            agent_model_name=event_keyword_matching_model,
            agent_model_source=event_keyword_matching_model_source,
            agent_api_key=event_keyword_matching_model_api_key,
            agent_prompt_version=event_keyword_matching_agent_prompt_version,
            agent_max_retries=agent_max_retries,
            agent_temperature=agent_temperature,
            background_tasks=background_tasks,
            judger_model_name=event_keyword_matching_judger_model,
            judger_model_source=event_keyword_matching_judger_model_source,
            judger_api_key=event_keyword_matching_judger_api_key,
            judger_prompt_version=event_keyword_matching_judger_prompt_version,
            judger_max_retries=judger_max_retries,
            judger_temperature=judger_temperature,
            logger=logger
        )
    logger.info("Keyword matching to events completed.")
    
    # Return event
    event_output : list[Event] = []
    for event_id in existed_event_ids | updated_event_ids| new_event_ids:
        event = EVENTS_DICT.get(event_id)
        if event:
            if event.id and event.title and event.summary and event.published_at_range and event.importance_score and event.keywords:
                event_output.append(event)
            else:
                if logger:
                    logger.error(f"Event with ID {event_id} is missing required attributes.")
                    if not event.id:
                        logger.error(f"Event with ID {event_id} has no id attribute.")
                    if not event.title:
                        logger.error(f"Event with ID {event_id} has no title attribute.")
                    if not event.summary:
                        logger.error(f"Event with ID {event_id} has no summary attribute.")
                    if not event.published_at_range:
                        logger.error(f"Event with ID {event_id} has no published_at_range attribute.")
                    if not event.importance_score:
                        logger.error(f"Event with ID {event_id} has no importance_score attribute.")
                    if not event.keywords:
                        logger.error(f"Event with ID {event_id} has no keywords attribute.")

        else:
            if logger:
                logger.error(f"Event with ID {event_id} not found in EVENTS_DICT.")
    
    if logger:
        logger.info(f"Pipeline completed. {len(event_output)} events generated.")
    
    return event_output
    
        

    

