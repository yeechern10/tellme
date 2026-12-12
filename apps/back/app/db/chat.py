"""Chat conversations and messages. Messages are stored as the LLM saw them (refs, never database ids).

A user message with a `job_id` is a note the server wrote when a chat build finished, not something the user
typed. Helpers take a dict_row cursor; the caller owns the transaction."""

import json
from typing import Optional
from uuid import UUID

import psycopg

from .schema import TABLE_NAMES

CONVERSATION_COLUMNS = "id, user_id, title, created_at, updated_at"
MESSAGE_COLUMNS = "id, conversation_id, role, content, tool_calls, tool_call_id, job_id, created_at"


def create_conversation(cursor: psycopg.Cursor, user_id: UUID, title: str) -> dict:
    cursor.execute(f"""INSERT INTO {TABLE_NAMES['chat_conversations']} (user_id, title) VALUES (%s, %s)
                       RETURNING {CONVERSATION_COLUMNS}""", (user_id, title))
    return cursor.fetchone()


def list_conversations(cursor: psycopg.Cursor, user_id: UUID) -> list[dict]:
    cursor.execute(f"""SELECT {CONVERSATION_COLUMNS} FROM {TABLE_NAMES['chat_conversations']}
                       WHERE user_id = %s ORDER BY updated_at DESC, id DESC""", (user_id,))
    return cursor.fetchall()


def get_conversation(cursor: psycopg.Cursor, user_id: UUID, conversation_id: UUID) -> Optional[dict]:
    """The conversation when it belongs to `user_id`, else None."""
    cursor.execute(f"""SELECT {CONVERSATION_COLUMNS} FROM {TABLE_NAMES['chat_conversations']}
                       WHERE id = %s AND user_id = %s""", (conversation_id, user_id))
    return cursor.fetchone()


def delete_conversation(cursor: psycopg.Cursor, user_id: UUID, conversation_id: UUID) -> bool:
    cursor.execute(f"DELETE FROM {TABLE_NAMES['chat_conversations']} WHERE id = %s AND user_id = %s",
                   (conversation_id, user_id))
    return cursor.rowcount > 0


def append_message(cursor: psycopg.Cursor, conversation_id: UUID, role: str, content: str,
                   tool_calls: Optional[list] = None, tool_call_id: Optional[str] = None,
                   job_id: Optional[UUID] = None) -> dict:
    cursor.execute(f"""INSERT INTO {TABLE_NAMES['chat_messages']}
                           (conversation_id, role, content, tool_calls, tool_call_id, job_id)
                       VALUES (%s, %s, %s, %s, %s, %s) RETURNING {MESSAGE_COLUMNS}""",
                   (conversation_id, role, content or "", json.dumps(tool_calls) if tool_calls else None,
                    tool_call_id, job_id))
    message = cursor.fetchone()
    cursor.execute(f"UPDATE {TABLE_NAMES['chat_conversations']} SET updated_at = now() WHERE id = %s",
                   (conversation_id,))
    return message


def recent_messages(cursor: psycopg.Cursor, conversation_id: UUID, limit: int) -> list[dict]:
    """The last `limit` messages, oldest first, starting at a user message so no tool call or tool result is
    cut off from its pair."""
    cursor.execute(f"""SELECT * FROM (SELECT {MESSAGE_COLUMNS} FROM {TABLE_NAMES['chat_messages']}
                                     WHERE conversation_id = %s ORDER BY created_at DESC, id DESC LIMIT %s) AS m
                       ORDER BY created_at, id""", (conversation_id, limit))
    rows = cursor.fetchall()
    start = next((i for i, m in enumerate(rows) if m["role"] == "user"), len(rows))
    return rows[start:]


def visible_messages(cursor: psycopg.Cursor, conversation_id: UUID) -> list[dict]:
    """What the user sees: their own messages and the assistant's answers (no tool traffic, no server notes)."""
    cursor.execute(f"""SELECT {MESSAGE_COLUMNS} FROM {TABLE_NAMES['chat_messages']}
                       WHERE conversation_id = %s
                         AND ((role = 'user' AND job_id IS NULL) OR (role = 'assistant' AND content <> ''))
                       ORDER BY created_at, id""", (conversation_id,))
    return cursor.fetchall()


def pending_job(cursor: psycopg.Cursor, conversation_id: UUID) -> Optional[dict]:
    """The conversation's latest chat build while it is queued or running, else None."""
    cursor.execute(f"""SELECT id AS job_id, status FROM {TABLE_NAMES['build_jobs']}
                       WHERE conversation_id = %s AND status IN ('queued', 'running')
                       ORDER BY created_at DESC LIMIT 1""", (conversation_id,))
    return cursor.fetchone()


def conversation_of_job(cursor: psycopg.Cursor, job_id: UUID) -> Optional[dict]:
    """{conversation_id, user_id} of a chat build, None when the job has no conversation (or it was deleted)."""
    cursor.execute(f"""SELECT j.conversation_id, c.user_id FROM {TABLE_NAMES['build_jobs']} AS j
                       JOIN {TABLE_NAMES['chat_conversations']} AS c ON c.id = j.conversation_id
                       WHERE j.id = %s""", (job_id,))
    return cursor.fetchone()
