"""Chat with the news agent. Every route needs a session for the same user id (403 otherwise); a conversation of
another user, or one that does not exist, is a 404."""

from datetime import datetime
from typing import Optional
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request, Response
from psycopg.rows import dict_row
from pydantic import BaseModel, Field

from ...chat.agent import cited_events, run_turn
from ...chat.tools import ChatContext
from ...core.config import Settings
from ...db import chat as db_chat
from ...packages import get_logger
from ..deps import get_settings, own_user

router = APIRouter()


class ConversationCreate(BaseModel):
    title: Optional[str] = Field(None, max_length=200)


class ConversationShow(BaseModel):
    id: UUID
    title: str
    created_at: datetime
    updated_at: datetime


class MessageShow(BaseModel):
    role: str
    content: str
    created_at: datetime


class PendingJob(BaseModel):
    job_id: UUID
    status: str


class CitedEvent(BaseModel):
    ref: str
    id: UUID
    title: str
    start: Optional[datetime] = None
    end: Optional[datetime] = None


class ConversationDetail(BaseModel):
    conversation: ConversationShow
    messages: list[MessageShow]
    pending_job: Optional[PendingJob] = None
    cited_events: list[CitedEvent] = []


class MessageCreate(BaseModel):
    content: str = Field(..., min_length=1, max_length=4000)


class TurnShow(BaseModel):
    message: MessageShow
    cited_events: list[CitedEvent]
    pending_job: Optional[PendingJob] = None


def _conversation_or_404(cursor, user_id: UUID, conversation_id: UUID) -> dict:
    conversation = db_chat.get_conversation(cursor, user_id, conversation_id)
    if conversation is None:
        raise HTTPException(status_code=404, detail="conversation not found")
    return conversation


@router.post("/users/{user_id}/conversations", status_code=201, response_model=ConversationShow)
def create_conversation(request: Request, user_id: UUID, payload: ConversationCreate,
                        user: dict = Depends(own_user)) -> ConversationShow:
    with request.app.state.db.connection() as conn:
        return ConversationShow(**db_chat.create_conversation(conn.cursor(row_factory=dict_row), user_id,
                                                              (payload.title or "").strip()))


@router.get("/users/{user_id}/conversations", response_model=list[ConversationShow])
def list_conversations(request: Request, user_id: UUID, user: dict = Depends(own_user)) -> list[ConversationShow]:
    with request.app.state.db.connection() as conn:
        return [ConversationShow(**c) for c in db_chat.list_conversations(conn.cursor(row_factory=dict_row), user_id)]


@router.get("/users/{user_id}/conversations/{conversation_id}", response_model=ConversationDetail)
def get_conversation(request: Request, user_id: UUID, conversation_id: UUID,
                     user: dict = Depends(own_user)) -> ConversationDetail:
    """The user's messages and the assistant's answers, the events those answers cite (by ref) and the chat
    build still running, if any."""
    with request.app.state.db.connection() as conn:
        cursor = conn.cursor(row_factory=dict_row)
        conversation = _conversation_or_404(cursor, user_id, conversation_id)
        messages = db_chat.visible_messages(cursor, conversation_id)
        answers = "\n".join(m["content"] for m in messages if m["role"] == "assistant")
        return ConversationDetail(conversation=ConversationShow(**conversation),
                                  messages=[MessageShow(**m) for m in messages],
                                  pending_job=db_chat.pending_job(cursor, conversation_id),
                                  cited_events=cited_events(cursor, conversation_id, answers))


@router.delete("/users/{user_id}/conversations/{conversation_id}", status_code=204)
def delete_conversation(request: Request, user_id: UUID, conversation_id: UUID,
                        user: dict = Depends(own_user)) -> Response:
    with request.app.state.db.connection() as conn:
        if not db_chat.delete_conversation(conn.cursor(row_factory=dict_row), user_id, conversation_id):
            raise HTTPException(status_code=404, detail="conversation not found")
    return Response(status_code=204)


@router.post("/users/{user_id}/conversations/{conversation_id}/messages", response_model=TurnShow)
def send_message(request: Request, user_id: UUID, conversation_id: UUID, payload: MessageCreate,
                 background_tasks: BackgroundTasks, user: dict = Depends(own_user),
                 settings: Settings = Depends(get_settings)) -> TurnShow:
    """One chat turn (plain `def`: runs in the threadpool while the model and tools work). The reply cites
    events by ref; `cited_events` maps those refs to events. The turn's judger runs after the response."""
    with request.app.state.db.connection() as conn:
        _conversation_or_404(conn.cursor(row_factory=dict_row), user_id, conversation_id)
    logger = get_logger("chat", log_level=settings.LOG_LEVEL)
    ctx = ChatContext(db=request.app.state.db, user_id=user_id, conversation_id=conversation_id, settings=settings,
                      embedding_model=request.app.state.embedding_model, jobs=getattr(request.app.state, "jobs", None),
                      logger=logger, user_language=user.get("user_language"))
    try:
        return TurnShow(**run_turn(ctx, payload.content, background_tasks))
    except Exception as e:
        logger.exception("Chat turn failed.")
        raise HTTPException(status_code=502, detail="the assistant could not answer; try again") from e
