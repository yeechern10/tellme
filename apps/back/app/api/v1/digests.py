"""The daily digest, for the Airflow DAG: start a run and poll it. Needs `Authorization: Bearer
<DIGEST_SERVICE_TOKEN>`; with the setting unset the routes answer 503."""

import secrets
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials

from ...core import digest
from ...core.config import Settings
from ..deps import bearer, get_settings

router = APIRouter()


def service_token(credentials: HTTPAuthorizationCredentials | None = Depends(bearer),
                  settings: Settings = Depends(get_settings)) -> None:
    expected = settings.DIGEST_SERVICE_TOKEN.get_secret_value() if settings.DIGEST_SERVICE_TOKEN else ""
    if not expected:
        raise HTTPException(status_code=503, detail="the digest is not configured (DIGEST_SERVICE_TOKEN)")
    given = credentials.credentials if credentials else ""
    if not secrets.compare_digest(given.encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="invalid service token", headers={"WWW-Authenticate": "Bearer"})


def _show(run: dict) -> dict:
    return {"digest_id": run["id"], "status": digest.run_status(run), **{k: v for k, v in run.items() if k != "id"}}


@router.post("/digests:run", status_code=202, dependencies=[Depends(service_token)])
def run_digest(request: Request, settings: Settings = Depends(get_settings)) -> dict:
    """Start the daily digest (one shared build, then emails), or return the run already in progress."""
    return _show(digest.start_digest(request.app.state.db, request.app.state.jobs, settings))


@router.get("/digests/{digest_id}", dependencies=[Depends(service_token)])
def get_digest(request: Request, digest_id: UUID) -> dict:
    run = digest.get_run(request.app.state.db, digest_id)
    if run is None:
        raise HTTPException(status_code=404, detail="digest run not found")
    return _show(run)
