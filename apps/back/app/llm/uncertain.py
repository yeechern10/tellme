"""Step 4b: resolve the articles grouping or resolution left uncertain, using their text.

The resolution prompt hands these articles on "for full-text review by another agent"; before Phase 6 they were
dropped. Up to `ARTICLES_PER_CALL` articles go in one call, each with at most `TEXT_CHARS` characters of text."""

from logging import Logger
from typing import Iterable, Optional
from uuid import UUID

from fastapi import BackgroundTasks
from langfuse import observe

from ..domain import Article, Event
from .agent_runner import AgentStep, run_agent, to_json
from .refs import RefMap

ARTICLES_PER_CALL = 8
TEXT_CHARS = 4000  # about 1,000 tokens: enough to identify the occurrence an article reports


def _article(ref: str, article: Article) -> dict:
    text = article.content or article.snippet or ""
    return {
        "article_ref": ref,
        "title": article.title,
        "source_name": article.source,
        "published_at": article.published_at,
        "text": text[:TEXT_CHARS],
        "text_truncated": not article.content or len(article.content) > TEXT_CHARS,
    }


def _event(ref: str, event: Event, articles_dict: dict[UUID, Article]) -> dict:
    return {
        "event_ref": ref,
        "event_title": event.title,
        "event_summary": event.summary,
        "published_at_range": (event.published_at_range_start, event.published_at_range_end),
        "representative_articles": [articles_dict[i].title for i in sorted(event.article_ids, key=str)[:5]
                                    if i in articles_dict],
    }


@observe(name="resolve_uncertain_articles")
def resolve_uncertain_articles(
    article_ids: list[UUID],
    candidate_event_ids: Iterable[UUID | str],
    articles_dict: dict[UUID, Article],
    events_dict: dict[UUID | str, Event],
    article_refs: RefMap[UUID],
    event_refs: RefMap[UUID | str],
    step: AgentStep,
    background_tasks: Optional[BackgroundTasks] = None,
    logger: Optional[Logger] = None,
) -> list[dict]:
    """One result (`UncertainResolutionAgentResult` as a dict) per call."""
    events = [_event(event_refs.ref(i), events_dict[i], articles_dict) for i in candidate_event_ids]
    results = []
    for index, start in enumerate(range(0, len(article_ids), ARTICLES_PER_CALL), start=1):
        batch = article_ids[start:start + ARTICLES_PER_CALL]
        content = {"articles": [_article(article_refs.ref(i), articles_dict[i]) for i in batch],
                   "candidate_events": events}
        if logger:
            logger.info(f"Resolving {len(batch)} uncertain articles against {len(events)} events.")
        results.append(run_agent(step, to_json(content), score_ref=f"U{index}", background_tasks=background_tasks,
                                 logger=logger).model_dump())
    return results
