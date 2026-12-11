from fastapi import APIRouter, Depends, BackgroundTasks, Request
from pydantic import BaseModel
from langfuse import observe, get_client

from ...core.config import Settings
from ...schemas import EventRequest, KeywordShow, ArticleShow, EventResponse
from ..deps import get_settings
from ...core.pipeline import article_event_pipeline
from ...packages import get_logger
from ...domain import Event

router = APIRouter()


def _keyword_path(keyword) -> list[str]:
    if not keyword.path_str:
        return [keyword.label]
    return [part.strip() for part in keyword.path_str.split(">")]


def build_event_response(events: list[Event]) -> EventResponse:
    """Serialize pipeline events. Keywords are listed by relevance, highest first."""
    shown = []
    for event in events:
        keywords = sorted(event.keywords.values(), key=lambda pair: pair[1], reverse=True)
        shown.append({
            "title": event.title,
            "summary": event.summary,
            "published_at_range": event.published_at_range,
            "importance_score": event.importance_score,
            "keywords": [KeywordShow(label=k.label, path=_keyword_path(k)) for k, _ in keywords],
            "articles": [
                ArticleShow(title=a.title, link=a.link, snippet=a.snippet, published_at=a.published_at,
                            source=a.source)
                for a in event.articles.values()
            ],
        })
    return EventResponse(events=shown)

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
    logger=logger,
    db=request.app.state.db,
    )
    
    get_client().update_current_span(
        metadata={
            "model_name": settings.ARTICLE_EVENT_GROUPING_AGENT_MODEL,
            "model_source": settings.ARTICLE_EVENT_GROUPING_AGENT_SOURCE,
            "temperature": settings.AGENT_TEMPERATURE,            
        }
    )
    
    response = build_event_response(events)
    logger.info(f"Built {len(response.events)} events.")
    return response
    
