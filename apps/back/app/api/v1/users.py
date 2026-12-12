"""Users, their subscriptions (keywords, locations, companies) and their feed of matching stored events.

No authentication: the API listens on loopback only (see `.agent/context.md`). Unknown user ids are 404;
unknown keywords, locations and invalid country codes are 422.
"""

from datetime import datetime
from typing import Optional
from uuid import UUID

import psycopg
from fastapi import APIRouter, HTTPException, Query, Request, Response
from psycopg.rows import dict_row
from pydantic import BaseModel, Field

from ...db import users as db_users
from ...db.insert_record import upsert_company
from ...db.retrieve import get_locations, list_feed_events
from ...schemas import CompanyShow, FeedResponse, LocationShow, feed_event_show
from .events import resolve_location_code

router = APIRouter()


class UserCreate(BaseModel):
    username: str = Field(..., min_length=1, max_length=100)
    country_code: Optional[str] = Field(None, description="ISO 3166-1 alpha-2 code of the user's country")
    user_language: Optional[str] = Field(None, description="e.g. 'en'")


class UserUpdate(BaseModel):
    username: Optional[str] = Field(None, min_length=1, max_length=100)
    country_code: Optional[str] = None
    user_language: Optional[str] = None


class UserShow(BaseModel):
    id: UUID
    username: str
    country_code: Optional[str] = None
    user_language: Optional[str] = None
    created_at: datetime


class KeywordSubscription(BaseModel):
    interest_level: Optional[float] = Field(None, ge=0, le=1)


class KeywordSubscriptionShow(BaseModel):
    source_id: str
    label: str
    path: list[str]
    interest_level: Optional[float] = None


class CompanySubscription(BaseModel):
    name: str = Field(..., min_length=1, description="The company's name; created if not known yet")
    aliases: list[str] = Field(default_factory=list)
    ticker: Optional[str] = None


class Subscriptions(BaseModel):
    keywords: list[KeywordSubscriptionShow]
    locations: list[LocationShow]
    companies: list[CompanyShow]


def _cursor(conn) -> psycopg.Cursor:
    return conn.cursor(row_factory=dict_row)


def _require_user(cursor, user_id: UUID) -> dict:
    user = db_users.get_user(cursor, user_id)
    if user is None:
        raise HTTPException(status_code=404, detail="user not found")
    return user


def _country_code(cursor, code: Optional[str]) -> Optional[str]:
    if code is None:
        return None
    normalized = code.strip().upper()
    location = get_locations(cursor, [normalized]).get(normalized)
    if location is None or location.kind != "country":
        raise HTTPException(status_code=422, detail=f"unknown country code {code!r}; see GET /v1/locations")
    return normalized


def _keyword_id(cursor, source_id: str) -> UUID:
    cursor.execute("SELECT id FROM keywords WHERE source_id = %s", (source_id,))
    row = cursor.fetchone()
    if row is None:
        raise HTTPException(status_code=422, detail=f"unknown keyword {source_id!r}; see GET /v1/keywords")
    return row["id"]


@router.post("/users", status_code=201, response_model=UserShow)
def create_user(request: Request, payload: UserCreate) -> UserShow:
    with request.app.state.db.connection() as conn:
        cursor = _cursor(conn)
        user = db_users.create_user(cursor, payload.username.strip(), _country_code(cursor, payload.country_code),
                                    payload.user_language)
    if user is None:
        raise HTTPException(status_code=409, detail="username already taken")
    return UserShow(**user)


@router.get("/users/{user_id}", response_model=UserShow)
def get_user(request: Request, user_id: UUID) -> UserShow:
    with request.app.state.db.connection() as conn:
        return UserShow(**_require_user(_cursor(conn), user_id))


@router.patch("/users/{user_id}", response_model=UserShow)
def update_user(request: Request, user_id: UUID, payload: UserUpdate) -> UserShow:
    fields = payload.model_dump(exclude_unset=True)
    with request.app.state.db.connection() as conn:
        cursor = _cursor(conn)
        _require_user(cursor, user_id)
        if fields.get("country_code") is not None:
            fields["country_code"] = _country_code(cursor, fields["country_code"])
        if "username" in fields:
            if fields["username"] is None:
                raise HTTPException(status_code=422, detail="username cannot be null")
            fields["username"] = fields["username"].strip()
        try:
            with conn.transaction():
                user = db_users.update_user(cursor, user_id, fields)
        except psycopg.errors.UniqueViolation as e:
            raise HTTPException(status_code=409, detail="username already taken") from e
    return UserShow(**user)


@router.delete("/users/{user_id}", status_code=204)
def delete_user(request: Request, user_id: UUID) -> Response:
    with request.app.state.db.connection() as conn:
        if not db_users.delete_user(_cursor(conn), user_id):
            raise HTTPException(status_code=404, detail="user not found")
    return Response(status_code=204)


@router.get("/users/{user_id}/subscriptions", response_model=Subscriptions)
def get_subscriptions(request: Request, user_id: UUID) -> Subscriptions:
    with request.app.state.db.connection() as conn:
        cursor = _cursor(conn)
        _require_user(cursor, user_id)
        subs = db_users.get_subscriptions(cursor, user_id)
    return Subscriptions(
        keywords=[KeywordSubscriptionShow(source_id=k["source_id"], label=k["label"],
                                          interest_level=k["interest_level"],
                                          path=[p.strip() for p in (k["path_str"] or k["label"]).split(">")])
                  for k in subs["keywords"]],
        locations=[LocationShow(code=loc["code"], name=loc["name"], kind=loc["kind"]) for loc in subs["locations"]],
        companies=[CompanyShow(**c) for c in subs["companies"]],
    )


@router.put("/users/{user_id}/keywords/{source_id}", status_code=204)
def subscribe_keyword(request: Request, user_id: UUID, source_id: str,
                      payload: Optional[KeywordSubscription] = None) -> Response:
    with request.app.state.db.connection() as conn:
        cursor = _cursor(conn)
        _require_user(cursor, user_id)
        db_users.subscribe_keyword(cursor, user_id, _keyword_id(cursor, source_id),
                                   payload.interest_level if payload else None)
    return Response(status_code=204)


@router.delete("/users/{user_id}/keywords/{source_id}", status_code=204)
def unsubscribe_keyword(request: Request, user_id: UUID, source_id: str) -> Response:
    with request.app.state.db.connection() as conn:
        cursor = _cursor(conn)
        _require_user(cursor, user_id)
        db_users.unsubscribe_keyword(cursor, user_id, _keyword_id(cursor, source_id))
    return Response(status_code=204)


@router.put("/users/{user_id}/locations/{code}", status_code=204)
def subscribe_location(request: Request, user_id: UUID, code: str) -> Response:
    with request.app.state.db.connection() as conn:
        cursor = _cursor(conn)
        _require_user(cursor, user_id)
        db_users.subscribe_location(cursor, user_id, resolve_location_code(cursor, code))
    return Response(status_code=204)


@router.delete("/users/{user_id}/locations/{code}", status_code=204)
def unsubscribe_location(request: Request, user_id: UUID, code: str) -> Response:
    with request.app.state.db.connection() as conn:
        cursor = _cursor(conn)
        _require_user(cursor, user_id)
        db_users.unsubscribe_location(cursor, user_id, resolve_location_code(cursor, code))
    return Response(status_code=204)


@router.put("/users/{user_id}/companies", response_model=CompanyShow)
def subscribe_company(request: Request, user_id: UUID, payload: CompanySubscription) -> CompanyShow:
    """Follow a company by name. A company not known yet is created, so it can be followed before any event
    mentions it."""
    with request.app.state.db.connection() as conn:
        cursor = _cursor(conn)
        _require_user(cursor, user_id)
        try:
            company = upsert_company(cursor, payload.name, payload.aliases, payload.ticker)
        except (ValueError, LookupError) as e:
            raise HTTPException(status_code=422, detail=str(e)) from e
        db_users.subscribe_company(cursor, user_id, company.id)
    return CompanyShow(id=company.id, name=company.name)


@router.delete("/users/{user_id}/companies/{company_id}", status_code=204)
def unsubscribe_company(request: Request, user_id: UUID, company_id: UUID) -> Response:
    with request.app.state.db.connection() as conn:
        cursor = _cursor(conn)
        _require_user(cursor, user_id)
        db_users.unsubscribe_company(cursor, user_id, company_id)
    return Response(status_code=204)


@router.get("/users/{user_id}/feed", response_model=FeedResponse)
def get_feed(
    request: Request,
    user_id: UUID,
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    since: Optional[datetime] = Query(None, description="Only events last published at or after this time"),
    until: Optional[datetime] = Query(None, description="Only events last published at or before this time"),
    min_importance: Optional[float] = Query(None, ge=0, le=1),
) -> FeedResponse:
    """Stored events matching any of the user's subscriptions, newest first, each with the subscriptions it
    matched. A push job can call this with `since` = its last run."""
    with request.app.state.db.connection() as conn:
        cursor = _cursor(conn)
        _require_user(cursor, user_id)
        items = list_feed_events(cursor, user_id, limit=limit, since=since, until=until,
                                 min_importance=min_importance, offset=offset)
    return FeedResponse(events=[feed_event_show(event, matched) for event, matched in items])
