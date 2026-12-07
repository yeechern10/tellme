from fastapi import APIRouter, Depends, BackgroundTasks, Request
from pydantic import BaseModel
from langfuse import observe, get_client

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
    settings=settings,
    query_list=payload.query_list,
    time_range=payload.time_range,
    language=payload.language,
    background_tasks=background_tasks,
    tokenizer=request.app.state.tokenizer,
    embedding_model=request.app.state.embedding_model,
    logger=logger
    )
    
    get_client().update_current_span(
        metadata={
            "model_name": settings.AGENT_MODEL if settings.AGENT_MODEL == settings.ARTICLE_EVENT_GROUPING_AGENT_MODEL else settings.ARTICLE_EVENT_GROUPING_AGENT_MODEL,
            "model_source": settings.AGENT_SOURCE if settings.AGENT_SOURCE == settings.ARTICLE_EVENT_GROUPING_AGENT_SOURCE else settings.ARTICLE_EVENT_GROUPING_AGENT_SOURCE,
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
    
