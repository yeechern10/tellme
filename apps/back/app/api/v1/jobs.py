"""The job API: start a build without holding the request open (`/v1/events:build` stays synchronous)."""

from datetime import datetime
from typing import Literal, Optional
from uuid import UUID

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, Field

from ...schemas import EventRequest, EventResponse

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
def submit_job(request: Request, payload: EventRequest, response: Response) -> JobCreated:
    job, created = request.app.state.jobs.submit(payload)
    if not created:
        response.status_code = 200
    return JobCreated(job_id=job["id"], status=job["status"])


@router.get("/jobs/{job_id}", response_model=JobShow)
def get_job(request: Request, job_id: UUID) -> JobShow:
    job = request.app.state.jobs.store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return JobShow(job_id=job["id"], **{k: v for k, v in job.items() if k not in ("id", "request_hash")
                                        and v is not None})
