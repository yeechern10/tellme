"""Step 3: group the new articles into candidate events by title."""

from logging import Logger
from typing import Optional
from uuid import UUID

from fastapi import BackgroundTasks
from langfuse import observe

from ..domain import Article
from .agent_runner import AgentStep, run_agent, to_json
from .refs import RefMap


@observe(name="group_articles_by_event")
def group_articles_by_event(
    to_process_article_ids: set[UUID],
    articles_dict: dict[UUID, Article],
    article_refs: RefMap[UUID],
    step: AgentStep,
    background_tasks: Optional[BackgroundTasks] = None,
    logger: Optional[Logger] = None,
) -> dict:
    article_list = []
    for article_id in to_process_article_ids:
        article = articles_dict.get(article_id)
        if not article:
            if logger:
                logger.error(f"Article with ID {article_id} not found in articles_dict.")
            continue
        article_list.append({
            "article_ref": article_refs.ref(article_id),
            "title": article.title,
            "source_name": article.source,
            "published_at": article.published_at,
        })

    if logger:
        logger.info(f"Grouping {len(article_list)} articles into events with {step.agent.source}/{step.agent.model}.")

    validated = run_agent(step, to_json(article_list), background_tasks=background_tasks, logger=logger)
    return validated.model_dump()
