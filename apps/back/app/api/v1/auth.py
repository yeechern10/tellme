"""Sign up, log in, log out. A session is an opaque bearer token; the database stores only its sha256.

Expiry is fixed at issue (`SESSION_TTL_DAYS`). Failed logins are limited per account and per client IP
(`LOGIN_MAX_FAILURES_*`, in memory). Unknown usernames and wrong passwords get the same 401.
"""

from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.security import HTTPAuthorizationCredentials
from pydantic import BaseModel, Field

from ...core import security
from ...core.config import Settings
from ...db import users as db_users
from ..deps import AuthLimiters, bearer, current_user, get_limiters, get_settings
from .users import UserShow, country_code_or_422, cursor_of, email_or_422, valid_username_or_422

router = APIRouter()

INVALID_LOGIN = "invalid username or password"


class SignupRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=100,
                          description="3-32 characters: letters, digits, '.', '_', '-'; case-insensitive")
    password: str = Field(..., description=f"{security.PASSWORD_MIN_CHARS}-{security.PASSWORD_MAX_CHARS} characters")
    country_code: Optional[str] = Field(None, description="ISO 3166-1 alpha-2 code of the user's country")
    user_language: Optional[str] = Field(None, max_length=20, description="e.g. 'en'")
    email: Optional[str] = Field(None, max_length=320, description="Optional; the daily digest is sent here")


class LoginRequest(BaseModel):
    username: str = Field(..., max_length=100)
    password: str = Field(..., max_length=security.PASSWORD_MAX_CHARS * 4)


class SessionShow(BaseModel):
    token: str = Field(..., description="Send as Authorization: Bearer <token>")
    expires_at: datetime
    user: UserShow


def client_ip(request: Request) -> str:
    return request.client.host if request.client else "unknown"


def check_limits(limiters: AuthLimiters, ip: str, account: Optional[str]) -> None:
    wait = max(limiters.ip.retry_after(f"ip:{ip}"), limiters.account.retry_after(f"user:{account}") if account else 0)
    if wait:
        raise HTTPException(status_code=429, detail="too many failed attempts; try again later",
                            headers={"Retry-After": str(wait)})


def password_or_422(password: str) -> str:
    problem = security.password_problem(password)
    if problem:
        raise HTTPException(status_code=422, detail=problem)
    return password


def _open_session(conn, user: dict, settings: Settings) -> SessionShow:
    token = security.new_session_token()
    expires_at = db_users.create_session(cursor_of(conn), user["id"], security.token_hash(token),
                                         settings.SESSION_TTL_DAYS)
    return SessionShow(token=token, expires_at=expires_at, user=UserShow(**user))


@router.post("/auth/signup", status_code=201, response_model=SessionShow,
             responses={409: {"description": "Username taken"}, 429: {"description": "Too many attempts"}})
def signup(request: Request, payload: SignupRequest, settings: Settings = Depends(get_settings),
           limiters: AuthLimiters = Depends(get_limiters)) -> SessionShow:
    """Create an account and log it in. A taken username (any case) is a 409 and never touches that account."""
    ip = client_ip(request)
    check_limits(limiters, ip, None)
    username = valid_username_or_422(payload.username)
    email = email_or_422(payload.email)
    password_hash = security.hash_password(password_or_422(payload.password))
    limiters.ip.fail(f"ip:{ip}")  # every signup counts against the IP, so one client cannot mass-create accounts
    with request.app.state.db.connection() as conn:
        cursor = cursor_of(conn)
        user = db_users.create_user(cursor, username, country_code_or_422(cursor, payload.country_code),
                                    payload.user_language, password_hash, email)
        if user is None:
            if email and db_users.email_taken(cursor, email):
                raise HTTPException(status_code=409, detail="email already in use")
            raise HTTPException(status_code=409, detail="username already taken")
        return _open_session(conn, user, settings)


@router.post("/auth/login", response_model=SessionShow,
             responses={401: {"description": INVALID_LOGIN}, 429: {"description": "Too many failed attempts"}})
def login(request: Request, payload: LoginRequest, settings: Settings = Depends(get_settings),
          limiters: AuthLimiters = Depends(get_limiters)) -> SessionShow:
    ip, username = client_ip(request), security.normalize_username(payload.username)
    check_limits(limiters, ip, username)
    with request.app.state.db.connection() as conn:
        cursor = cursor_of(conn)
        credentials = db_users.get_user_credentials(cursor, username)
        stored = credentials["password_hash"] if credentials else None
        # Unknown user, account without a password, or wrong password: same work, same answer.
        ok = security.verify_password(payload.password, stored or security.DUMMY_HASH)
        if not ok or credentials is None or stored is None:
            limiters.ip.fail(f"ip:{ip}")
            limiters.account.fail(f"user:{username}")
            raise HTTPException(status_code=401, detail=INVALID_LOGIN, headers={"WWW-Authenticate": "Bearer"})
        limiters.account.reset(f"user:{username}")
        if security.needs_rehash(stored):
            db_users.set_password(cursor, credentials["id"], security.hash_password(payload.password))
        return _open_session(conn, db_users.get_user(cursor, credentials["id"]), settings)


@router.post("/auth/logout", status_code=204)
def logout(request: Request, credentials: HTTPAuthorizationCredentials | None = Depends(bearer)) -> Response:
    """End this session. Idempotent: an unknown, expired or missing token is also a 204."""
    if credentials is not None and credentials.credentials:
        with request.app.state.db.connection() as conn:
            db_users.delete_session(cursor_of(conn), security.token_hash(credentials.credentials))
    return Response(status_code=204)


@router.get("/auth/me", response_model=UserShow)
def me(user: dict = Depends(current_user)) -> UserShow:
    return UserShow(**user)
