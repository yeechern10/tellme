from dataclasses import dataclass
from functools import lru_cache
from uuid import UUID

from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from psycopg.rows import dict_row

from app.core.config import Settings, settings
from app.core.security import AttemptLimiter, token_hash
from app.db import users as db_users


@lru_cache
def get_settings() -> Settings:
    return settings


bearer = HTTPBearer(auto_error=False, description="Session token from POST /v1/auth/signup or /v1/auth/login")


@dataclass(frozen=True)
class Session:
    user: dict
    token_hash: bytes


def _unauthorized(detail: str) -> HTTPException:
    return HTTPException(status_code=401, detail=detail, headers={"WWW-Authenticate": "Bearer"})


def current_session(request: Request,
                    credentials: HTTPAuthorizationCredentials | None = Depends(bearer)) -> Session:
    """The caller's live session; 401 when the token is missing, unknown, expired or revoked."""
    if credentials is None or credentials.scheme.lower() != "bearer" or not credentials.credentials:
        raise _unauthorized("not logged in: send Authorization: Bearer <token>")
    digest = token_hash(credentials.credentials)
    with request.app.state.db.connection() as conn:
        user = db_users.get_session_user(conn.cursor(row_factory=dict_row), digest)
    if user is None:
        raise _unauthorized("session expired or invalid: log in again")
    return Session(user=user, token_hash=digest)


def optional_user(request: Request,
                  credentials: HTTPAuthorizationCredentials | None = Depends(bearer)) -> dict | None:
    """The caller when a live session token is sent, else None (never a 401): for open routes that record
    interest signals for logged-in users."""
    if credentials is None or credentials.scheme.lower() != "bearer" or not credentials.credentials:
        return None
    with request.app.state.db.connection() as conn:
        return db_users.get_session_user(conn.cursor(row_factory=dict_row), token_hash(credentials.credentials))


def current_user(session: Session = Depends(current_session)) -> dict:
    return session.user


def own_user(user_id: UUID, user: dict = Depends(current_user)) -> dict:
    """The caller, when the path's user_id is the caller's own id; 403 otherwise. Identity is the user id only."""
    if user["id"] != user_id:
        raise HTTPException(status_code=403, detail="you can only access your own user")
    return user


@dataclass
class AuthLimiters:
    account: AttemptLimiter
    ip: AttemptLimiter


def get_limiters(request: Request, settings: Settings = Depends(get_settings)) -> AuthLimiters:
    """Failed-login limiters, one set per app (in memory: the API runs a single process)."""
    limiters = getattr(request.app.state, "auth_limiters", None)
    if limiters is None:
        window = settings.LOGIN_FAILURE_WINDOW_SECONDS
        limiters = AuthLimiters(account=AttemptLimiter(settings.LOGIN_MAX_FAILURES_PER_ACCOUNT, window),
                                ip=AttemptLimiter(settings.LOGIN_MAX_FAILURES_PER_IP, window))
        request.app.state.auth_limiters = limiters
    return limiters
