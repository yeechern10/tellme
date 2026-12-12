from datetime import datetime
from typing import Optional
from uuid import UUID

from fastapi import APIRouter, Depends, BackgroundTasks, HTTPException, Query, Request
from psycopg.rows import dict_row
from langfuse import observe, get_client

from ...core.config import Settings
from ...schemas import (EventRequest, EventResponse, StoredEventResponse, StoredEventShow,  # noqa: F401
                        build_event_response, stored_event_show)  # EventResponse, build_event_response re-exported
from ..deps import get_settings, optional_user
from ...db.interests import add_signals
from ...core.pipeline import article_event_pipeline
from ...db.insert_record import find_company
from ...db.retrieve import get_locations, get_stored_event, list_recent_events
from ...domain import Company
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
    


@router.get("/events", response_model=StoredEventResponse)
def list_events(
    request: Request,
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    since: Optional[datetime] = Query(None, description="Only events last published at or after this time"),
    until: Optional[datetime] = Query(None, description="Only events last published at or before this time"),
    keyword: Optional[str] = Query(None, description="A keyword source_id (GET /v1/keywords); includes the keywords below it"),
    min_importance: Optional[float] = Query(None, ge=0, le=1, description="Only events at least this important"),
    location: Optional[str] = Query(None, description="An ISO code (GET /v1/locations); a country includes its "
                                                      "subdivisions"),
    company: Optional[str] = Query(None, description="A company name or alias (GET /v1/companies)"),
    user: Optional[dict] = Depends(optional_user),
    settings: Settings = Depends(get_settings),
) -> StoredEventResponse:
    """Stored events, newest first, in the build response's shape plus each event's id, locations and companies.
    An unknown location code or company name is a 422; a known one with no events gives an empty list."""
    with request.app.state.db.connection() as conn:
        cursor = conn.cursor(row_factory=dict_row)
        location_code = resolve_location_code(cursor, location) if location else None
        company_id = resolve_company(cursor, company).id if company else None
        events = list_recent_events(cursor, limit=limit, since=since, until=until, keyword=keyword,
                                    min_importance=min_importance, offset=offset, location=location_code,
                                    company_id=company_id)
        if user is not None:  # a logged-in filter is an interest signal
            topics = [("location", location_code)] if location_code else []
            topics += [("company", str(company_id))] if company_id else []
            if keyword:
                cursor.execute("SELECT id FROM keywords WHERE source_id = %s", (keyword,))
                row = cursor.fetchone()
                topics += [("keyword", str(row["id"]))] if row else []
            record_signals(conn, user["id"], topics, settings.INTEREST_W_FILTER, settings)
    return StoredEventResponse(events=[stored_event_show(e) for e in events])


def resolve_location_code(cursor, code: str) -> str:
    """The stored location code for `code` (case-insensitive), else a 422."""
    normalized = code.strip().upper()
    if normalized not in get_locations(cursor, [normalized]):
        raise HTTPException(status_code=422, detail=f"unknown location code {code!r}; see GET /v1/locations")
    return normalized


def resolve_company(cursor, name: str) -> Company:
    """The company `name` names (normalized name, then alias), else a 422."""
    try:
        company = find_company(cursor, name)
    except LookupError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    if company is None:
        raise HTTPException(status_code=422, detail=f"unknown company {name!r}; see GET /v1/companies")
    return company


def record_signals(conn, user_id: UUID, topics: list, weight: float, settings: Settings) -> None:
    """Add interest signals in a savepoint; a failure is logged and never fails the read."""
    if not topics:
        return
    try:
        with conn.transaction():
            add_signals(conn.cursor(row_factory=dict_row), user_id, topics, weight, settings.INTEREST_HALF_LIFE_DAYS)
    except Exception:
        get_logger("interests").exception("Could not record interest signals.")


@router.get("/events/{event_id}", response_model=StoredEventShow)
def get_event(request: Request, event_id: UUID, user: Optional[dict] = Depends(optional_user),
              settings: Settings = Depends(get_settings)) -> StoredEventShow:
    with request.app.state.db.connection() as conn:
        event = get_stored_event(conn.cursor(row_factory=dict_row), event_id)
        if event is not None and user is not None:  # opening an event credits its places and companies
            topics = [("location", code) for code in event.locations]
            topics += [("company", str(company_id)) for company_id in event.companies]
            record_signals(conn, user["id"], topics, settings.INTEREST_W_VIEW, settings)
    if event is None:
        raise HTTPException(status_code=404, detail="event not found")
    return stored_event_show(event)
