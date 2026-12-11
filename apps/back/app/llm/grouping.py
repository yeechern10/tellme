"""Step 3: group the new articles into candidate events by title.

When the articles don't fit one call (the model's context, or `GROUPING_MAX_ARTICLES` for the size of the
answer), they are grouped in batches of articles published close together. Group refs get a batch prefix
(`B2_G_1`). An event split over two batches is joined again in resolution, where later groups see the events
created for earlier ones."""

from logging import Logger
from typing import Optional
from uuid import UUID

from fastapi import BackgroundTasks
from langfuse import observe

from ..domain import Article

from .agent_runner import AgentStep, run_agent, to_json
from .tokenizer import get_model_context_window_size
from .refs import RefMap

GROUPING_MAX_ARTICLES = 100  # the answer lists every article; keep it well inside the output limit
OUTPUT_TOKENS_PER_ARTICLE = 30  # B0: ~25 output tokens per grouped article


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

    article_list.sort(key=lambda a: (a["published_at"] is None, str(a["published_at"]), a["article_ref"]))
    batches = grouping_batches(article_list, step, logger)
    if logger:
        logger.info(f"Grouping {len(article_list)} articles into events with {step.agent.source}/{step.agent.model}"
                    f" in {len(batches)} call(s).")

    if len(batches) == 1:
        validated = run_agent(step, to_json(batches[0]), background_tasks=background_tasks, logger=logger)
        return validated.model_dump()

    merged = {"event_groups": [], "non_event_articles": [], "uncertain_articles": []}
    for index, batch in enumerate(batches, start=1):
        result = run_agent(step, to_json(batch), score_ref=f"B{index}", background_tasks=background_tasks,
                           logger=logger).model_dump()
        for group in result["event_groups"]:
            merged["event_groups"].append({**group, "group_ref": f"B{index}_{group['group_ref']}"})
        merged["non_event_articles"] += result["non_event_articles"]
        merged["uncertain_articles"] += result["uncertain_articles"]
    return merged


def grouping_batches(article_list: list[dict], step: AgentStep, logger: Optional[Logger] = None) -> list[list[dict]]:
    """Split the grouping input so each call's input and answer fit the agent's context window."""
    context = get_model_context_window_size(step.agent.model, step.agent.source, logger, num_ctx=step.agent.num_ctx)
    budget = context - len(step.prompt) // 3 - 1000  # prompt and message framing
    batches: list[list[dict]] = [[]]
    used = 0
    for item in article_list:
        cost = len(to_json(item)) // 3 + 1 + OUTPUT_TOKENS_PER_ARTICLE
        if batches[-1] and (used + cost > budget or len(batches[-1]) >= GROUPING_MAX_ARTICLES):
            batches.append([])
            used = 0
        batches[-1].append(item)
        used += cost
    return batches
