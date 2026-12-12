"""Step 5: write or update each event's summary, then store the event and its article links."""

import json
from datetime import datetime
from logging import Logger
from typing import Optional
from uuid import UUID

from fastapi import BackgroundTasks
from langchain_huggingface import HuggingFaceEmbeddings
from langfuse import observe
from psycopg.rows import dict_row

from ..db.connect_db import Database
from ..db.insert_record import insert_event_article_relationships, insert_events_record, upsert_company
from ..db.retrieve import get_locations
from ..db.update_record import replace_event_entities, update_event_summary
from ..domain import Article, Company, Event, Location
from .agent_runner import AgentStep, run_agent, to_json
from .outputs.event_summary_result import EventCompany, EventLocation
from .embedding import embedding_event
from .tokenizer import TokenizerWrapper, get_model_context_window_size


def _summary_article(article: Article, content: str, truncated: bool) -> dict:
    """One entry of the summary prompt's `articles` list (event_summary_agent prompt, Input section)."""
    return {
        "article_title": article.title,
        "article_source": article.source,
        "article_published_at": article.published_at.isoformat() if article.published_at else None,
        "article_content": content,
        "content_truncated": truncated,
    }


def get_contents(
    article_ids: set[UUID],
    articles_dict: dict[UUID, Article],
    model_name: str,
    model_source: str,
    sys_prompt: str,
    max_output_tokens: int,
    tokenizer: TokenizerWrapper = None,
    logger=None,
    reserved_tokens: int = 0,
    max_input_tokens: Optional[int] = None,
    num_ctx: Optional[int] = None,
    ) -> list[list[dict]]:
    """Split the articles into batches of summary-prompt article dicts that fit the model's input budget.

    Articles are ordered oldest first. An article uses its full text, or its snippet (marked truncated) when
    there is none; articles with neither are skipped. An article too long for one batch is split into chunks,
    one per batch, each marked truncated. `reserved_tokens` covers the rest of the user message (the event
    part of the JSON); `max_input_tokens` overrides the model's context window minus the output budget.
    """
    if max_input_tokens is None:
        context_window = get_model_context_window_size(model_name, model_source, logger, num_ctx=num_ctx)
        max_input_tokens = context_window - max_output_tokens - 1000  # buffer for message framing
    tokenizer = tokenizer or TokenizerWrapper(model_name, model_source, logger)

    def count(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=False))

    budget = max_input_tokens - count(sys_prompt) - reserved_tokens
    articles = [articles_dict[i] for i in article_ids if i in articles_dict]
    articles.sort(key=lambda a: (a.published_at is None, a.published_at or datetime.min, a.title))

    batches: list[list[dict]] = []
    batch: list[dict] = []
    used = 0
    for article in articles:
        text = article.content or article.snippet
        if not text:
            if logger:
                logger.warning(f"Article {article.id} has no content or snippet. Skipping this article.")
            continue
        item = _summary_article(article, text, truncated=not article.content)
        size = count(json.dumps(item))
        if used + size <= budget:
            batch.append(item)
            used += size
            continue
        if size <= budget:  # fits in a batch of its own
            batches.append(batch)
            batch, used = [item], size
            continue

        # Longer than a whole batch: split the text into chunks, each in its own batch.
        overhead = count(json.dumps(_summary_article(article, "", truncated=True)))
        room = budget - overhead
        if room < 50:
            if logger:
                logger.warning(f"No token budget left for article {article.id}. Skipping this article.")
            continue
        if batch:
            batches.append(batch)
            batch, used = [], 0
        ids = tokenizer.encode(text, add_special_tokens=False)
        for start in range(0, len(ids), room):
            chunk = tokenizer.decode(ids[start:start + room], skip_special_tokens=True)
            batches.append([_summary_article(article, chunk, truncated=True)])

    if batch:
        batches.append(batch)
    return [b for b in batches if b]


def get_published_at_range(
    event: Event,
    articles: dict[UUID, Article],
    current_start=None, current_end=None
    ):
    for id in event.article_ids:
        article = articles.get(id)
        if article:
            published_at = article.published_at
            if published_at:
                if current_start is None or published_at < current_start:
                    current_start = published_at
                if current_end is None or published_at > current_end:
                    current_end = published_at
    return current_start, current_end


@observe(name="event_summary")
def event_summary(
    event_id: UUID | str,
    event_dict: dict[UUID | str, Event],
    articles_dict: dict[UUID, Article],
    event_ref: str,
    step: AgentStep,
    db: Database,
    tokenizer: Optional[TokenizerWrapper] = None,
    embedding_model: Optional[HuggingFaceEmbeddings] = None,
    background_tasks: Optional[BackgroundTasks] = None,
    logger: Optional[Logger] = None,
) -> None:
    event = event_dict.get(event_id)
    if not event:
        if logger:
            logger.error(f"Event with ID {event_id} not found in event_dict.")
        return None

    new_article_ids = event.new_article_ids
    if not new_article_ids:
        if event.summary:  # nothing new and already summarized
            if logger:
                logger.info(f"No new articles to summarize for event {event_id}.")
            return None
        if logger:
            logger.warning(f"No new articles for event {event_id} and no summary yet; summarizing its articles.")
        new_article_ids = event.article_ids

    # Locations and companies as the agent last returned them (prompt v1.1.0+); None until it returns any.
    locations: Optional[list[EventLocation]] = None
    companies: Optional[list[EventCompany]] = None

    def event_input() -> dict:
        if locations is None:
            current_locations = [{"country_code": loc.country_code,
                                  "subdivision_code": loc.code if loc.kind == "subdivision" else None,
                                  "name": loc.name} for loc in event.locations.values()]
        else:
            current_locations = [loc.model_dump() for loc in locations]
        current_companies = ([{"name": c.name} for c in event.companies.values()] if companies is None
                             else [{"name": c.name} for c in companies])
        return {
            "event_title": event.title,
            "current_summary": event.summary,
            "current_confidence_score": event.confidence_score,
            "current_importance_score": event.importance_score,
            "current_locations": current_locations,
            "current_companies": current_companies,
        }

    # The event part of the message grows by at most one summary (max_output_tokens) between batches.
    max_output_tokens = step.max_output_tokens or 1000
    contents = get_contents(
        article_ids=new_article_ids,
        articles_dict=articles_dict,
        model_name=step.agent.model,
        model_source=step.agent.source,
        sys_prompt=step.prompt,
        max_output_tokens=max_output_tokens,
        tokenizer=tokenizer,
        logger=logger,
        reserved_tokens=max_output_tokens + 200 + len(json.dumps(event_input())),
        num_ctx=step.agent.num_ctx,
    )

    if not contents:
        if logger:
            logger.warning(f"Event {event_ref} has no article text to summarize.")
        if event.id is None:
            return None  # never store an event without a summary
        with db.connection() as conn, conn.transaction():
            insert_event_article_relationships(conn.cursor(row_factory=dict_row), event, logger=logger)
        _attach_new_articles(event, new_article_ids, articles_dict)
        return None

    for batch_index, content_batch in enumerate(contents, start=1):
        # Each batch sees the summary written from the batches before it.
        validated = run_agent(
            step,
            to_json({"event": event_input(), "articles": content_batch}),
            score_ref=f"{event_ref}-{batch_index}",
            judge=batch_index == len(contents),  # judged once per event: the final summary, which covers every batch
            background_tasks=background_tasks,
            logger=logger,
        )
        event.summary = validated.summary
        event.confidence_score = validated.confidence_score
        event.importance_score = validated.importance_score
        if validated.locations is not None:
            locations = validated.locations
        if validated.companies is not None:
            companies = validated.companies
        if logger:
            logger.debug(f"Event {event_ref} summary after batch {batch_index}/{len(contents)}: {validated.summary}")

    _attach_new_articles(event, new_article_ids, articles_dict)
    event.published_at_range_start, event.published_at_range_end = get_published_at_range(
        event, articles_dict, event.published_at_range_start, event.published_at_range_end)

    # Embedding event title and summary for future vector search
    embedding_event(event, embedding_model=embedding_model)

    with db.connection() as conn, conn.transaction():
        cursor = conn.cursor(row_factory=dict_row)
        if not event.id:
            insert_events_record(cursor, event, logger=logger)
        else:
            update_event_summary(cursor, event, logger=logger)
        insert_event_article_relationships(cursor, event, logger=logger)
        if locations is not None or companies is not None:
            if locations is not None:
                event.locations = resolve_locations(cursor, locations, event_ref, logger)
            if companies is not None:
                event.companies = resolve_companies(cursor, companies, event_ref, logger)
            replace_event_entities(cursor, event)


def resolve_locations(cursor, locations: list[EventLocation], event_ref: str,
                      logger: Optional[Logger] = None) -> dict[str, Location]:
    """The stored locations the agent named. An unknown subdivision falls back to its country; an unknown
    country is dropped (logged), like an invented ref."""
    def clean(code: Optional[str]) -> str:
        return (code or "").strip().upper()

    known = get_locations(cursor, [c for loc in locations
                                   for c in (clean(loc.country_code), clean(loc.subdivision_code)) if c])
    resolved: dict[str, Location] = {}
    for loc in locations:
        country, subdivision = clean(loc.country_code), clean(loc.subdivision_code)
        if subdivision in known and known[subdivision].kind == "subdivision":
            resolved[subdivision] = known[subdivision]
            continue
        if subdivision and logger:
            logger.warning(f"Event {event_ref}: unknown subdivision {subdivision!r} ({loc.name}); "
                           f"using its country {country!r}.")
        if country in known and known[country].kind == "country":
            resolved[country] = known[country]
        elif logger:
            logger.warning(f"Event {event_ref}: unknown country code {country!r} ({loc.name}); ignoring it.")
    return resolved


def resolve_companies(cursor, companies: list[EventCompany], event_ref: str,
                      logger: Optional[Logger] = None) -> dict[UUID, Company]:
    """The stored company for each name the agent returned, created when new."""
    resolved: dict[UUID, Company] = {}
    for company in companies:
        try:
            stored = upsert_company(cursor, company.name, company.aliases, company.ticker, logger=logger)
        except (ValueError, LookupError) as e:
            if logger:
                logger.warning(f"Event {event_ref}: company {company.name!r} skipped: {e}")
            continue
        resolved[stored.id] = stored
    return resolved


def _attach_new_articles(event: Event, article_ids: set[UUID], articles_dict: dict[UUID, Article]) -> None:
    event.article_ids.update(article_ids)
    for article_id in article_ids:
        article = articles_dict.get(article_id)
        if article:
            event.articles[article_id] = article
