"""One chat turn: load the conversation, run the tool-calling agent, store what it said and did.

The model sees only stored messages and tool results, which carry refs (`E_n`, `A_n`, `J_n`), never database
ids (hard constraint). The turn's judger is queued in `background_tasks` and never runs before the reply is
returned. When a chat build finishes, `chat_job_followup` runs one more turn server-side with a note.
"""

import json
from datetime import UTC, datetime
from logging import Logger
from typing import Any, Callable, Optional
from uuid import UUID

from fastapi import BackgroundTasks
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langfuse import get_client, observe
from langgraph.errors import GraphRecursionError
from psycopg.rows import dict_row
from pydantic import BaseModel

from ..core.config import Settings
from ..db import chat as db_chat
from ..db.schema import TABLE_NAMES
from ..llm.agent_runner import AgentStep
from ..llm.evaluation.llm_judger import score_agent_output
from ..packages import get_langfuse_callback_for_current_span, get_llm_client
from .extract import extract_and_record
from .refs import REF_RE, ConversationRefs
from .tools import ChatContext, make_tools

NOTE_PREFIX = "[note] "
GAVE_UP = "I could not finish looking that up. Please ask a narrower question."


def chat_step(settings: Settings) -> AgentStep:
    return AgentStep.from_settings(settings, "chat", BaseModel)


def _text(message: BaseMessage) -> str:
    return message.text if isinstance(message.text, str) else message.text()


def _to_langchain(row: dict) -> BaseMessage:
    if row["role"] == "user":
        return HumanMessage(content=row["content"])
    if row["role"] == "tool":
        return ToolMessage(content=row["content"], tool_call_id=row["tool_call_id"] or "")
    return AIMessage(content=row["content"], tool_calls=row["tool_calls"] or [])


def _store(cursor, conversation_id: UUID, message: BaseMessage) -> None:
    if isinstance(message, ToolMessage):
        db_chat.append_message(cursor, conversation_id, "tool", _text(message), tool_call_id=message.tool_call_id)
    elif isinstance(message, AIMessage):
        calls = [{"id": c["id"], "name": c["name"], "args": c["args"]} for c in message.tool_calls] or None
        db_chat.append_message(cursor, conversation_id, "assistant", _text(message), tool_calls=calls)


def cited_events(cursor, conversation_id: UUID, text: str) -> list[dict]:
    """Events the reply cites by a ref of this conversation, in order of first mention; invented refs dropped."""
    refs = ConversationRefs(cursor, conversation_id)
    found: dict[str, UUID] = {}
    for match in REF_RE.finditer(text or ""):
        ref = match.group(0)
        target = refs.resolve(ref) if match.group(1) == "E" and ref not in found else None
        if target:
            found[ref] = target[1]
    if not found:
        return []
    cursor.execute(f"""SELECT id, title, published_at_range_start AS start, published_at_range_end AS "end"
                       FROM {TABLE_NAMES['events']} WHERE id = ANY(%s)""", (list(found.values()),))
    rows = {row["id"]: row for row in cursor.fetchall()}
    return [{"ref": ref, **rows[event_id]} for ref, event_id in found.items() if event_id in rows]


@observe(name="chat_turn")
def run_turn(ctx: ChatContext, user_text: Optional[str], background_tasks: BackgroundTasks,
             tool_note: Optional[str] = None, note_job_id: Optional[UUID] = None) -> dict:
    """Store the user's message (or a server note), run the agent, store its messages and return
    {message, cited_events, pending_job}. Raises when the model call fails."""
    settings, step = ctx.settings, chat_step(ctx.settings)
    with ctx.db.connection() as conn:
        cursor = conn.cursor(row_factory=dict_row)
        if user_text is not None:
            db_chat.append_message(cursor, ctx.conversation_id, "user", user_text)
            if not db_chat.get_conversation(cursor, ctx.user_id, ctx.conversation_id)["title"]:
                cursor.execute(f"UPDATE {TABLE_NAMES['chat_conversations']} SET title = %s WHERE id = %s",
                               (user_text.strip()[:60], ctx.conversation_id))
        else:
            db_chat.append_message(cursor, ctx.conversation_id, "user", NOTE_PREFIX + (tool_note or ""),
                                   job_id=note_job_id)
        history = db_chat.recent_messages(cursor, ctx.conversation_id, settings.CHAT_HISTORY_MESSAGES)
    messages = [_to_langchain(row) for row in history]

    model = get_llm_client(model_source=step.agent.source, model_name=step.agent.model, api_key=step.agent.api_key,
                           temperature=step.agent.temperature, timeout=step.agent.timeout,
                           num_ctx=step.agent.num_ctx, logger=ctx.logger)
    agent = create_agent(model=model, tools=make_tools(ctx), system_prompt=step.prompt)
    try:
        result = agent.invoke({"messages": messages},
                              config={"recursion_limit": 2 * settings.CHAT_MAX_TOOL_CALLS + 1,
                                      "callbacks": [get_langfuse_callback_for_current_span()],
                                      "metadata": step.metadata})
        new_messages = result["messages"][len(messages):]
    except GraphRecursionError:
        ctx.logger.warning(f"Chat turn hit the tool-call limit ({settings.CHAT_MAX_TOOL_CALLS}).")
        new_messages = [AIMessage(content=GAVE_UP)]
    if not new_messages or not isinstance(new_messages[-1], AIMessage) or new_messages[-1].tool_calls:
        new_messages.append(AIMessage(content=GAVE_UP))
    reply = _text(new_messages[-1])

    with ctx.db.connection() as conn:
        cursor = conn.cursor(row_factory=dict_row)
        for message in new_messages:
            _store(cursor, ctx.conversation_id, message)
        cited = cited_events(cursor, ctx.conversation_id, reply)
        pending = db_chat.pending_job(cursor, ctx.conversation_id)

    if user_text is not None:  # learn interests from the message, after the reply
        previous = next((row["content"] for row in reversed(history[:-1])
                         if row["role"] == "assistant" and row["content"]), None)
        background_tasks.add_task(_learn, ctx, user_text, previous)
    if step.judger:
        transcript = [{"role": m.type if m.type != "human" else "user", "content": _text(m)}
                      for m in messages + new_messages[:-1]]
        client = get_client()
        background_tasks.add_task(
            score_agent_output, agent_input=json.dumps(transcript), agent_output=reply,
            agent_model_name=step.agent.model, agent_model_source=step.agent.source,
            agent_prompt_version=step.agent.prompt_version, agent_temperature=step.agent.temperature,
            trace_id=client.get_current_trace_id() if client else None,
            observation_id=client.get_current_observation_id() if client else None,
            judger_name="chat_judger", score_ref=f"turn_{len(history)}",
            judger_model_name=step.judger.model, judger_model_source=step.judger.source,
            judger_prompt_version=step.judger.prompt_version, judger_temperature=step.judger.temperature,
            max_retries=step.judger.max_retries, api_key=step.judger.api_key, judger_timeout=step.judger.timeout,
            judger_num_ctx=step.judger.num_ctx, logger=ctx.logger)
    return {"message": {"role": "assistant", "content": reply, "created_at": datetime.now(UTC)},
            "cited_events": cited, "pending_job": pending}


def _learn(ctx: ChatContext, user_text: str, previous_assistant: Optional[str]) -> None:
    try:
        extract_and_record(ctx.db, ctx.settings, ctx.embedding_model, ctx.user_id, user_text, previous_assistant,
                           ctx.logger)
    except Exception:
        ctx.logger.exception("Could not learn interests from a chat message.")


def chat_job_followup(db, settings: Settings, embedding_model: Any, jobs: Any,
                      logger: Logger) -> Callable[[dict], None]:
    """An on_finished callback: when a chat build ends, answer in its conversation with a note saying how it
    ended. Jobs without a (still existing) conversation are ignored."""
    def followup(job: dict) -> None:
        if job.get("source") != "chat" or not job.get("conversation_id"):
            return
        with db.connection() as conn:
            cursor = conn.cursor(row_factory=dict_row)
            owner = db_chat.conversation_of_job(cursor, job["id"])
            if owner is None:
                return
            ref = ConversationRefs(cursor, owner["conversation_id"]).ref("job", job["id"])
            cursor.execute(f"SELECT user_language FROM {TABLE_NAMES['users']} WHERE id = %s", (owner["user_id"],))
            language = (cursor.fetchone() or {}).get("user_language")
        if job["status"] == "succeeded":
            count = len((job.get("result") or {}).get("events") or [])
            note = f"{ref} finished: {count} events were built or updated. Search the stored events again " \
                   "and answer the user's last question."
        else:
            note = f"{ref} failed: {job.get('error') or 'unknown error'}. Tell the user briefly."
        ctx = ChatContext(db=db, user_id=owner["user_id"], conversation_id=owner["conversation_id"],
                          settings=settings, embedding_model=embedding_model, jobs=jobs, logger=logger,
                          user_language=language)
        tasks = BackgroundTasks()
        run_turn(ctx, None, tasks, tool_note=note, note_job_id=job["id"])
        for task in tasks.tasks:  # already off the request path: run the judger here
            task.func(*task.args, **task.kwargs)
    return followup
