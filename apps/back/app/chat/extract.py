"""Silent interest learning from chat: one structured call per user message, run after the reply is returned.

The agent lists companies, ISO location codes and topics; each is resolved (companies created when new, unknown
codes and unmatched topics skipped) and its learned score raised by INTEREST_W_CHAT."""

from logging import Logger
from typing import Any, Optional
from uuid import UUID

from fastapi import BackgroundTasks
from psycopg.rows import dict_row

from ..core.config import Settings
from ..core.interests import resolve_company, resolve_keyword, resolve_location
from ..db.interests import Topic, add_signals
from ..llm.agent_runner import AgentStep, run_agent, to_json
from ..llm.outputs import ChatInterestResult


def extract_and_record(db, settings: Settings, embedding_model: Any, user_id: UUID, user_text: str,
                       previous_assistant: Optional[str], logger: Logger) -> list[Topic]:
    """Extract the message's interests, record them as learned signals and return the topics recorded."""
    step = AgentStep.from_settings(settings, "chat_interest", ChatInterestResult)
    judgers = BackgroundTasks()
    result = run_agent(step, to_json({"message": user_text, "previous_assistant": previous_assistant}),
                       score_ref="chat_interest", background_tasks=judgers, logger=logger)
    topics: list[Topic] = []
    with db.connection() as conn:
        cursor = conn.cursor(row_factory=dict_row)
        for name in result.companies:
            company_id = resolve_company(cursor, name, create=True)
            topics += [("company", str(company_id))] if company_id else []
        for code in result.locations:
            location = resolve_location(cursor, code)
            topics += [("location", location)] if location else []
        for text in result.topics:
            keyword_id = resolve_keyword(cursor, text, embedding_model, settings.INTEREST_KEYWORD_MIN_SIMILARITY)
            topics += [("keyword", str(keyword_id))] if keyword_id else []
        add_signals(cursor, user_id, topics, settings.INTEREST_W_CHAT, settings.INTEREST_HALF_LIFE_DAYS)
    for task in judgers.tasks:  # already off the request path
        task.func(*task.args, **task.kwargs)
    return list(dict.fromkeys(topics))
