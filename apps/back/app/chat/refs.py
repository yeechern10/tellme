"""Per-conversation refs for the ids the chat model must not see (hard constraint: no UUIDs to LLMs).

`E_n` events, `A_n` articles, `J_n` jobs. A ref is stored in `chat_refs`, so `E_3` means the same event for the
whole conversation, across turns and processes."""

import re
from typing import Literal, Optional
from uuid import UUID

import psycopg

from ..db.schema import TABLE_NAMES

Kind = Literal["event", "article", "job"]
PREFIX = {"event": "E", "article": "A", "job": "J"}
REF_RE = re.compile(r"\b([EAJ])_(\d+)\b")


class ConversationRefs:
    def __init__(self, cursor: psycopg.Cursor, conversation_id: UUID):
        self.cursor = cursor
        self.conversation_id = conversation_id

    def ref(self, kind: Kind, target_id: UUID) -> str:
        """The target's ref in this conversation, allocating the next one for its kind when new."""
        table = TABLE_NAMES["chat_refs"]
        self.cursor.execute(f"SELECT ref FROM {table} WHERE conversation_id = %s AND kind = %s AND target_id = %s",
                            (self.conversation_id, kind, target_id))
        row = self.cursor.fetchone()
        if row:
            return row["ref"]
        # serialize allocation per conversation (a build follow-up may run beside a user turn)
        self.cursor.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (f"chat_refs:{self.conversation_id}",))
        self.cursor.execute(f"""
            INSERT INTO {table} (conversation_id, ref, kind, target_id)
            SELECT %(c)s, %(p)s || '_' || (COALESCE(max(split_part(ref, '_', 2)::int), 0) + 1), %(k)s, %(t)s
            FROM {table} WHERE conversation_id = %(c)s AND kind = %(k)s
            ON CONFLICT (conversation_id, kind, target_id) DO NOTHING""",
            {"c": self.conversation_id, "p": PREFIX[kind], "k": kind, "t": target_id})
        self.cursor.execute(f"SELECT ref FROM {table} WHERE conversation_id = %s AND kind = %s AND target_id = %s",
                            (self.conversation_id, kind, target_id))
        return self.cursor.fetchone()["ref"]

    def resolve(self, ref: str) -> Optional[tuple[str, UUID]]:
        """(kind, id) for a ref of this conversation; None for unknown or invented refs."""
        self.cursor.execute(f"SELECT kind, target_id FROM {TABLE_NAMES['chat_refs']} "
                            "WHERE conversation_id = %s AND ref = %s", (self.conversation_id, (ref or "").strip()))
        row = self.cursor.fetchone()
        return (row["kind"], row["target_id"]) if row else None
