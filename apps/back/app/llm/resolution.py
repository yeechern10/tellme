"""Step 4: attach a group of articles to an existing event or create a new one."""

from logging import Logger
from typing import Iterable, Optional
from uuid import UUID

from fastapi import BackgroundTasks
from langfuse import observe

from ..domain import Article, Event
from .agent_runner import AgentStep, run_agent, to_json


def _event_candidate(event: Event, articles_dict: dict[UUID, Article]) -> dict:
    return {
        "event_ref": event.ref_id,
        "event_title": event.title,
        "event_summary": event.summary,
        "published_at_range": (event.published_at_range_start, event.published_at_range_end),
        "representative_article": [articles_dict[article_id].title for article_id in list(event.article_ids)[:5]
                                   if article_id in articles_dict],
    }


@observe(name="event_resolution")
def event_resolution(
    grouped_article_ids: list[UUID],
    similar_article_event_ids: Iterable[UUID],
    same_batch_event_ids: Iterable[UUID | str],
    articles_dict: dict[UUID, Article],
    events_dict: dict[UUID | str, Event],
    step: AgentStep,
    group_ref: str = "",
    background_tasks: Optional[BackgroundTasks] = None,
    logger: Optional[Logger] = None,
) -> dict:
    content = {
        "articles": [{
            "article_ref": articles_dict[article_id].ref_id,
            "title": articles_dict[article_id].title,
            "snippet": articles_dict[article_id].snippet,
            "source_name": articles_dict[article_id].source,
            "published_at": articles_dict[article_id].published_at,
        } for article_id in grouped_article_ids],
        "similar_article_events": [_event_candidate(events_dict[i], articles_dict) for i in similar_article_event_ids],
        "same_batch_events": [_event_candidate(events_dict[i], articles_dict) for i in same_batch_event_ids],
    }
    validated = run_agent(step, to_json(content), score_ref=group_ref, background_tasks=background_tasks,
                          logger=logger)
    return validated.model_dump()
