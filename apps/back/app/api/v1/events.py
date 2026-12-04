from fastapi import APIRouter, Depends, BackgroundTasks, Request
from pydantic import BaseModel
from langfuse import observe, get_client

from ...llm.detect_event import TokenizerWrapper

from ...core.config import Settings
from ...schemas import EventRequest, KeywordShow, ArticleShow, EventResponse
from ..deps import get_settings
from ...core.pipeline import article_event_pipeline
from ...packages import get_logger

router = APIRouter()

class TaskCreated(BaseModel):
    task_id: str
    status: str = "pending"

@router.post("/events:build")
@observe(name="build_events")
async def build_events(
    request: Request,
    payload: EventRequest,
    background_tasks: BackgroundTasks,
    settings: Settings = Depends(get_settings),
):
    logger = get_logger("build_events", log_level=settings.LOG_LEVEL)
    logger.info("Building events...")    
    
    events = article_event_pipeline(
    search_api=settings.SEARCH_API,
    search_api_key=settings.search_api_key.get_secret_value(),
    query_list=payload.query_list,
    time_range=payload.time_range,
    language=payload.language,
    article_event_grouping_model=settings.ARTICLE_EVENT_GROUPING_AGENT_MODEL,
    article_event_grouping_model_source=settings.ARTICLE_EVENT_GROUPING_AGENT_SOURCE,
    article_event_grouping_agent_prompt_version=settings.ARTICLE_EVENT_GROUPING_AGENT_PROMPT_VERSION,
    article_event_grouping_model_api_key=settings.article_event_grouping_api_key.get_secret_value(),
    event_resolution_model=settings.EVENT_RESOLUTION_AGENT_MODEL,
    event_resolution_model_source=settings.EVENT_RESOLUTION_AGENT_SOURCE,
    event_resolution_agent_prompt_version=settings.EVENT_RESOLUTION_AGENT_PROMPT_VERSION,
    event_resolution_model_api_key=settings.event_resolution_api_key.get_secret_value(),
    event_summary_model=settings.EVENT_SUMMARY_AGENT_MODEL,
    event_summary_model_source=settings.EVENT_SUMMARY_AGENT_SOURCE,
    event_summary_agent_prompt_version=settings.EVENT_SUMMARY_AGENT_PROMPT_VERSION,
    event_summary_model_api_key=settings.event_summary_api_key.get_secret_value(),
    event_summary_max_output_tokens=settings.EVENT_SUMMARY_MAX_OUTPUT_TOKENS,
    event_keyword_matching_agent_prompt_version=settings.EVENT_KEYWORD_MATCHING_AGENT_PROMPT_VERSION,
    event_keyword_matching_model=settings.EVENT_KEYWORD_MATCHING_AGENT_MODEL,
    event_keyword_matching_model_source=settings.EVENT_KEYWORD_MATCHING_AGENT_SOURCE,
    event_keyword_matching_model_api_key=settings.event_keyword_matching_api_key.get_secret_value(),
    agent_max_retries=settings.AGENT_MAX_RETRIES,
    agent_temperature=settings.AGENT_TEMPERATURE,
    log_level=settings.LOG_LEVEL,
    background_tasks=background_tasks,
    tokenizer=request.app.state.tokenizer,
    article_event_grouping_judger_model=settings.ARTICLE_EVENT_GROUPING_JUDGER_MODEL,
    article_event_grouping_judger_model_source=settings.ARTICLE_EVENT_GROUPING_JUDGER_SOURCE,
    article_event_grouping_judger_api_key=settings.article_event_grouping_judger_api_key.get_secret_value(),
    article_event_grouping_judger_prompt_version=settings.ARTICLE_EVENT_GROUPING_JUDGER_PROMPT_VERSION,
    event_resolution_judger_model=settings.EVENT_RESOLUTION_JUDGER_MODEL,
    event_resolution_judger_model_source=settings.EVENT_RESOLUTION_JUDGER_SOURCE,
    event_resolution_judger_api_key=settings.event_resolution_judger_api_key.get_secret_value(),
    event_resolution_judger_prompt_version=settings.EVENT_RESOLUTION_JUDGER_PROMPT_VERSION,
    event_summary_judger_model=settings.EVENT_SUMMARY_JUDGER_MODEL,
    event_summary_judger_model_source=settings.EVENT_SUMMARY_JUDGER_SOURCE,
    event_summary_judger_api_key=settings.event_summary_judger_api_key.get_secret_value(),
    event_summary_judger_prompt_version=settings.EVENT_SUMMARY_JUDGER_PROMPT_VERSION,
    event_keyword_matching_judger_model=settings.EVENT_KEYWORD_MATCHING_JUDGER_MODEL,
    event_keyword_matching_judger_model_source=settings.EVENT_KEYWORD_MATCHING_JUDGER_SOURCE,
    event_keyword_matching_judger_api_key=settings.event_keyword_matching_judger_api_key.get_secret_value(),
    event_keyword_matching_judger_prompt_version=settings.EVENT_KEYWORD_MATCHING_JUDGER_PROMPT_VERSION,
    judger_max_retries=settings.JUDGER_MAX_RETRIES,
    judger_temperature=settings.JUDGER_TEMPERATURE,
    embedding_model=request.app.state.embedding_model,
    logger=logger
    )
    
    get_client().update_current_span(
        metadata={
            "model_name": settings.EVENT_KEYWORD_MATCHING_AGENT_MODEL,
            "model_source": settings.EVENT_KEYWORD_MATCHING_AGENT_SOURCE,
            "temperature": settings.AGENT_TEMPERATURE,            
        }
    )
    
    response = []
    for event in events:
        keywords = sorted(event.keywords.values(), key=lambda k: k[1]) # Sort keywords by importance score
        keywords_show = []
        for keyword in keywords:
            keywords_show.append(KeywordShow(
                label=keyword[0].label,
                path=[path.strip() for path in keyword[0].path_str.split(">")]
            ))
        
        response.append({
            # "event_id": str(event.id),
            "title": event.title,
            "summary": event.summary,
            "published_at_range": event.published_at_range,
            "importance_score": event.importance_score,
            "keywords": keywords_show,
            "articles": [
                ArticleShow(
                    title=article.title,
                    link=article.link,
                    snippet=article.snippet,
                    published_at=article.published_at,
                    source=article.source
                ) for article in event.articles.values()
            ]
        })
        
    logger.info(f"Built {len(response)} events.")
    
    return EventResponse(events=response)
    