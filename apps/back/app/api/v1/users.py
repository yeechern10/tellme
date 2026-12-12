"""Users, their subscriptions (keywords, locations, companies) and their feed of matching stored events.

Accounts are created by POST /v1/auth/signup. Every route here needs the caller's session token and acts only on
the caller's own user id (403 for any other id, including ids that do not exist). Unknown keywords, locations and
invalid country codes are 422.
"""

from datetime import UTC, datetime, timedelta
from typing import Optional
from uuid import UUID

import psycopg
from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from psycopg.rows import dict_row
from pydantic import BaseModel, Field

from ...core import security
from ...db import users as db_users
from ...db.insert_record import upsert_company
from ...core.interest_import import EXPORT_PROMPT, import_interests
from ...db.interests import forget_topic, learned_topics
from ...db.retrieve import get_locations, list_feed_events
from ...schemas import CompanyShow, FeedResponse, LocationShow, TodayResponse, feed_event_show, today_event_show
from ...db.today import list_today_events
from ...core.config import Settings
from ..deps import AuthLimiters, Session, current_session, get_limiters, get_settings, own_user
from .events import resolve_location_code

router = APIRouter()
OWN = [Depends(own_user)]  # 401 without a session, 403 for another user's id


class UserUpdate(BaseModel):
    username: Optional[str] = Field(None, min_length=1, max_length=100)
    country_code: Optional[str] = None
    user_language: Optional[str] = Field(None, max_length=20)
    email: Optional[str] = Field(None, max_length=320, description="Empty string or null clears it")


class PasswordChange(BaseModel):
    current_password: str = Field(..., max_length=security.PASSWORD_MAX_CHARS * 4)
    new_password: str


class UserShow(BaseModel):
    id: UUID
    username: str
    country_code: Optional[str] = None
    user_language: Optional[str] = None
    created_at: datetime
    email: Optional[str] = None
    onboarded_at: Optional[datetime] = None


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


def cursor_of(conn) -> psycopg.Cursor:
    return conn.cursor(row_factory=dict_row)


def country_code_or_422(cursor, code: Optional[str]) -> Optional[str]:
    if code is None:
        return None
    normalized = code.strip().upper()
    location = get_locations(cursor, [normalized]).get(normalized)
    if location is None or location.kind != "country":
        raise HTTPException(status_code=422, detail=f"unknown country code {code!r}; see GET /v1/locations")
    return normalized


def email_or_422(raw: Optional[str]) -> Optional[str]:
    try:
        return security.normalize_email(raw)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=f"invalid email address {raw!r}") from e


def valid_username_or_422(raw: str) -> str:
    """The normalized username (trimmed, lower case), else a 422 naming the rule it breaks."""
    username = security.normalize_username(raw)
    problem = security.username_problem(username)
    if problem:
        raise HTTPException(status_code=422, detail=problem)
    return username


def _keyword_id(cursor, source_id: str) -> UUID:
    cursor.execute("SELECT id FROM keywords WHERE source_id = %s", (source_id,))
    row = cursor.fetchone()
    if row is None:
        raise HTTPException(status_code=422, detail=f"unknown keyword {source_id!r}; see GET /v1/keywords")
    return row["id"]


@router.get("/users/{user_id}", response_model=UserShow)
def get_user(user_id: UUID, user: dict = Depends(own_user)) -> UserShow:
    return UserShow(**user)


@router.patch("/users/{user_id}", response_model=UserShow, dependencies=OWN)
def update_user(request: Request, user_id: UUID, payload: UserUpdate) -> UserShow:
    fields = payload.model_dump(exclude_unset=True)
    with request.app.state.db.connection() as conn:
        cursor = cursor_of(conn)
        if fields.get("country_code") is not None:
            fields["country_code"] = country_code_or_422(cursor, fields["country_code"])
        if "username" in fields:
            if fields["username"] is None:
                raise HTTPException(status_code=422, detail="username cannot be null")
            fields["username"] = valid_username_or_422(fields["username"])
        if "email" in fields:
            fields["email"] = email_or_422(fields["email"])
        try:
            with conn.transaction():
                user = db_users.update_user(cursor, user_id, fields)
        except psycopg.errors.UniqueViolation as e:
            which = "email already in use" if "email" in (e.diag.constraint_name or "") else "username already taken"
            raise HTTPException(status_code=409, detail=which) from e
    return UserShow(**user)


@router.post("/users/{user_id}/onboarding:complete", response_model=UserShow, dependencies=OWN)
def complete_onboarding(request: Request, user_id: UUID, settings: Settings = Depends(get_settings)) -> UserShow:
    """Finish the sign-up interest step: needs at least ONBOARDING_MIN_FOLLOWS follows. Repeating it is a no-op."""
    with request.app.state.db.connection() as conn:
        cursor = cursor_of(conn)
        if db_users.follow_count(cursor, user_id) < settings.ONBOARDING_MIN_FOLLOWS:
            raise HTTPException(status_code=422, detail=f"follow at least {settings.ONBOARDING_MIN_FOLLOWS} "
                                                        "keywords, locations or companies first")
        return UserShow(**db_users.complete_onboarding(cursor, user_id))


@router.delete("/users/{user_id}", status_code=204, dependencies=OWN)
def delete_user(request: Request, user_id: UUID) -> Response:
    with request.app.state.db.connection() as conn:
        db_users.delete_user(cursor_of(conn), user_id)  # sessions go with it (ON DELETE CASCADE)
    return Response(status_code=204)


@router.put("/users/{user_id}/password", status_code=204, dependencies=OWN,
            responses={403: {"description": "Wrong current password"}, 429: {"description": "Too many attempts"}})
def change_password(request: Request, user_id: UUID, payload: PasswordChange,
                    session: Session = Depends(current_session),
                    limiters: AuthLimiters = Depends(get_limiters)) -> Response:
    """Set a new password. Every other session of the user is logged out; this one stays."""
    account = f"user:{session.user['username']}"
    wait = limiters.account.retry_after(account)
    if wait:
        raise HTTPException(status_code=429, detail="too many failed attempts; try again later",
                            headers={"Retry-After": str(wait)})
    problem = security.password_problem(payload.new_password)
    if problem:
        raise HTTPException(status_code=422, detail=problem)
    with request.app.state.db.connection() as conn:
        cursor = cursor_of(conn)
        if not security.verify_password(payload.current_password, db_users.get_password_hash(cursor, user_id)):
            limiters.account.fail(account)
            raise HTTPException(status_code=403, detail="current password is wrong")  # 401 means: no session
        limiters.account.reset(account)
        db_users.set_password(cursor, user_id, security.hash_password(payload.new_password))
        db_users.delete_user_sessions(cursor, user_id, keep_token_hash=session.token_hash)
    return Response(status_code=204)


@router.get("/users/{user_id}/subscriptions", response_model=Subscriptions, dependencies=OWN)
def get_subscriptions(request: Request, user_id: UUID) -> Subscriptions:
    with request.app.state.db.connection() as conn:
        cursor = cursor_of(conn)
        subs = db_users.get_subscriptions(cursor, user_id)
    return Subscriptions(
        keywords=[KeywordSubscriptionShow(source_id=k["source_id"], label=k["label"],
                                          interest_level=k["interest_level"],
                                          path=[p.strip() for p in (k["path_str"] or k["label"]).split(">")])
                  for k in subs["keywords"]],
        locations=[LocationShow(code=loc["code"], name=loc["name"], kind=loc["kind"]) for loc in subs["locations"]],
        companies=[CompanyShow(**c) for c in subs["companies"]],
    )


@router.put("/users/{user_id}/keywords/{source_id}", status_code=204, dependencies=OWN)
def subscribe_keyword(request: Request, user_id: UUID, source_id: str,
                      payload: Optional[KeywordSubscription] = None) -> Response:
    with request.app.state.db.connection() as conn:
        cursor = cursor_of(conn)
        db_users.subscribe_keyword(cursor, user_id, _keyword_id(cursor, source_id),
                                   payload.interest_level if payload else None)
    return Response(status_code=204)


@router.delete("/users/{user_id}/keywords/{source_id}", status_code=204, dependencies=OWN)
def unsubscribe_keyword(request: Request, user_id: UUID, source_id: str) -> Response:
    with request.app.state.db.connection() as conn:
        cursor = cursor_of(conn)
        db_users.unsubscribe_keyword(cursor, user_id, _keyword_id(cursor, source_id))
    return Response(status_code=204)


@router.put("/users/{user_id}/locations/{code}", status_code=204, dependencies=OWN)
def subscribe_location(request: Request, user_id: UUID, code: str) -> Response:
    with request.app.state.db.connection() as conn:
        cursor = cursor_of(conn)
        db_users.subscribe_location(cursor, user_id, resolve_location_code(cursor, code))
    return Response(status_code=204)


@router.delete("/users/{user_id}/locations/{code}", status_code=204, dependencies=OWN)
def unsubscribe_location(request: Request, user_id: UUID, code: str) -> Response:
    with request.app.state.db.connection() as conn:
        cursor = cursor_of(conn)
        db_users.unsubscribe_location(cursor, user_id, resolve_location_code(cursor, code))
    return Response(status_code=204)


@router.put("/users/{user_id}/companies", response_model=CompanyShow, dependencies=OWN)
def subscribe_company(request: Request, user_id: UUID, payload: CompanySubscription) -> CompanyShow:
    """Follow a company by name. A company not known yet is created, so it can be followed before any event
    mentions it."""
    with request.app.state.db.connection() as conn:
        cursor = cursor_of(conn)
        try:
            company = upsert_company(cursor, payload.name, payload.aliases, payload.ticker)
        except (ValueError, LookupError) as e:
            raise HTTPException(status_code=422, detail=str(e)) from e
        db_users.subscribe_company(cursor, user_id, company.id)
    return CompanyShow(id=company.id, name=company.name)


@router.delete("/users/{user_id}/companies/{company_id}", status_code=204, dependencies=OWN)
def unsubscribe_company(request: Request, user_id: UUID, company_id: UUID) -> Response:
    with request.app.state.db.connection() as conn:
        cursor = cursor_of(conn)
        db_users.unsubscribe_company(cursor, user_id, company_id)
    return Response(status_code=204)


@router.get("/users/{user_id}/interests", dependencies=OWN)
def get_interests(request: Request, user_id: UUID, settings: Settings = Depends(get_settings)) -> dict:
    """Pinned interests (the follows, as in /subscriptions) and learned ones with their current scores."""
    pinned = get_subscriptions(request, user_id)
    with request.app.state.db.connection() as conn:
        learned = learned_topics(cursor_of(conn), user_id, settings.INTEREST_HALF_LIFE_DAYS)
    return {"pinned": pinned, "learned": [{"type": r["topic_type"], "key": r["topic_key"], "label": r["label"],
                                            "score": r["score"]} for r in learned]}


@router.delete("/users/{user_id}/interests/{topic_type}/{topic_key}", status_code=204, dependencies=OWN)
def forget_interest(request: Request, user_id: UUID, topic_type: str, topic_key: str) -> Response:
    """Forget a learned topic (its score starts again from zero)."""
    with request.app.state.db.connection() as conn:
        if not forget_topic(cursor_of(conn), user_id, topic_type, topic_key):
            raise HTTPException(status_code=404, detail="no such learned interest")
    return Response(status_code=204)


class InterestImport(BaseModel):
    text: str = Field(..., max_length=20000, description="The TELLME-INTERESTS v1 block from GET /v1/interests:export-prompt")


@router.get("/interests:export-prompt")
def export_prompt() -> dict:
    """A prompt to give your own chat AI; paste its answer into POST /v1/users/{id}/interests:import."""
    return {"prompt": EXPORT_PROMPT}


@router.post("/users/{user_id}/interests:import", dependencies=OWN)
def import_user_interests(request: Request, user_id: UUID, payload: InterestImport,
                          settings: Settings = Depends(get_settings)) -> dict:
    """Follow every company, location and topic of the block that matches; report each item."""
    with request.app.state.db.connection() as conn:
        try:
            items = import_interests(cursor_of(conn), user_id, payload.text, request.app.state.embedding_model,
                                     settings.INTEREST_KEYWORD_MIN_SIMILARITY)
        except ValueError as e:
            raise HTTPException(status_code=422, detail=str(e)) from e
    return {"items": items}


@router.get("/users/{user_id}/today", response_model=TodayResponse, dependencies=OWN)
def get_today(request: Request, user_id: UUID,
              since: Optional[datetime] = Query(None, description="Events updated at or after this time "
                                                                  "(default: the last 24 hours)"),
              settings: Settings = Depends(get_settings)) -> TodayResponse:
    """Stored events matching the user's pinned and top learned interests, ranked (see `app/db/today.py`)."""
    since = since or datetime.now(UTC) - timedelta(hours=24)
    with request.app.state.db.connection() as conn:
        items = list_today_events(cursor_of(conn), user_id, since, settings.TODAY_MAX_EVENTS,
                                  settings.INTEREST_HALF_LIFE_DAYS, settings.DIGEST_LEARNED_TOPICS_PER_USER)
    return TodayResponse(events=[today_event_show(e, rank, matched) for e, rank, matched in items])


@router.get("/users/{user_id}/feed", response_model=FeedResponse, dependencies=OWN)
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
        cursor = cursor_of(conn)
        items = list_feed_events(cursor, user_id, limit=limit, since=since, until=until,
                                 min_importance=min_importance, offset=offset)
    return FeedResponse(events=[feed_event_show(event, matched) for event, matched in items])
