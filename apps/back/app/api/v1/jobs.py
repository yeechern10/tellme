"""The job API: start a build without holding the request open (`/v1/events:build` stays synchronous).

Submitting a job (paid) needs a session token; the submitter's id is stored for audit. Reading a job by id stays
open: knowing a job id is not proof of owning it, and nothing here checks ownership."""

from datetime import datetime
from typing import Literal, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from psycopg.rows import dict_row
from pydantic import BaseModel, Field

from ...core.config import Settings
from ...db.users import subscription_queries
from ...schemas import EventRequest, EventResponse
from ..deps import current_user, get_settings

router = APIRouter()


class JobCreated(BaseModel):
    job_id: UUID
    status: Literal["queued", "running", "succeeded", "failed"]


class FailedEvent(BaseModel):
    title: str
    error: str


class JobShow(BaseModel):
    job_id: UUID
    status: Literal["queued", "running", "succeeded", "failed"]
    request: EventRequest
    created_at: datetime
    started_at: Optional[datetime] = None
    finished_at: Optional[datetime] = None
    error: Optional[str] = Field(None, description="Why the job failed")
    failed_events: list[FailedEvent] = Field(default_factory=list,
                                             description="Events left out of the result because a step failed")
    result: Optional[EventResponse] = Field(None, description="Set when the job succeeded")


@router.post("/jobs", status_code=202, response_model=JobCreated,
             responses={200: {"model": JobCreated, "description": "The same request is already queued or running"}})
def submit_job(request: Request, payload: EventRequest, response: Response,
               user: dict = Depends(current_user)) -> JobCreated:
    job, created = request.app.state.jobs.submit(payload, user["id"])
    if not created:
        response.status_code = 200
    return JobCreated(job_id=job["id"], status=job["status"])


class SubscriptionJobRequest(BaseModel):
    time_range: Literal["pd", "pw", "pm", "py"] = "pd"
    language: str = "en"


@router.post("/jobs:subscriptions", status_code=202, response_model=JobCreated,
             responses={200: {"model": JobCreated, "description": "The same request is already queued or running"},
                        422: {"description": "You follow no company or location"}})
def submit_subscription_job(request: Request, payload: SubscriptionJobRequest, response: Response,
                            settings: Settings = Depends(get_settings),
                            user: dict = Depends(current_user)) -> JobCreated:
    """A normal build job whose queries are the companies (first) and locations the caller follows, at most
    SUBSCRIPTION_MAX_QUERIES. Each build is paid."""
    with request.app.state.db.connection() as conn:
        queries = subscription_queries(conn.cursor(row_factory=dict_row), user["id"],
                                       settings.SUBSCRIPTION_MAX_QUERIES)
    if not queries:
        raise HTTPException(status_code=422, detail="you follow no companies or locations to search for")
    return submit_job(request, EventRequest(query_list=queries, time_range=payload.time_range,
                                            language=payload.language), response, user)


@router.get("/jobs/{job_id}", response_model=JobShow)
def get_job(request: Request, job_id: UUID) -> JobShow:
    job = request.app.state.jobs.store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return JobShow(job_id=job["id"], **{k: v for k, v in job.items() if k not in ("id", "request_hash", "user_id")
                                        and v is not None})
