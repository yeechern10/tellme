from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends, BackgroundTasks, Query, Request
from psycopg.rows import dict_row
from langfuse import observe, get_client

from ...core.config import Settings
from ...schemas import EventRequest, EventResponse, build_event_response  # noqa: F401 (re-exported)
from ..deps import get_settings
from ...core.pipeline import article_event_pipeline
from ...db.retrieve import list_recent_events
from ...packages import get_logger

router = APIRouter()


@router.post("/events:build")
@observe(name="build_events")
def build_events(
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
    


@router.get("/events", response_model=EventResponse)
def list_events(
    request: Request,
    limit: int = Query(20, ge=1, le=100),
    since: Optional[datetime] = Query(None, description="Only events last published at or after this time"),
) -> EventResponse:
    """Stored events, newest first, in the same shape as a build's response."""
    with request.app.state.db.connection() as conn:
        events = list_recent_events(conn.cursor(row_factory=dict_row), limit=limit, since=since)
    return build_event_response(events)
