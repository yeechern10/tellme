"""The event pipeline: collect articles, load what the DB already knows, then group, resolve, summarize and tag.

Each stage reads and updates one `PipelineState`. Stages call the step functions through this module's
globals (`collect_article_pipeline`, `group_articles_by_event`, ...); `tools/baseline.py` times them there.
"""

import contextvars
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from logging import Logger
from typing import Literal, Optional
from uuid import UUID

from fastapi import BackgroundTasks
from langchain_huggingface import HuggingFaceEmbeddings
from langfuse import get_client
from psycopg.rows import dict_row
from tqdm import tqdm

from ..db.connect_db import Database, DirectDatabase
from ..db.retrieve import get_articles_events, get_event_keywords, get_similar_articles, load_event_entities
from ..db.update_record import mark_articles_discarded
from ..domain import Article, Event, Keyword
from ..llm.agent_runner import PipelineSteps
from ..llm.grouping import group_articles_by_event
from ..llm.match_keyword import match_keywords_to_event
from ..llm.refs import RefMap
from ..llm.resolution import event_resolution
from ..llm.summary import event_summary
from ..llm.tokenizer import TokenizerWrapper
from ..llm.uncertain import ARTICLES_PER_CALL, resolve_uncertain_articles
from ..packages import collect_article_pipeline, get_logger
from .config import Settings

EventKey = UUID | str  # stored events by UUID; events created in this run by "new_event_<n>"


@dataclass
class PipelineState:
    articles: dict[UUID, Article] = field(default_factory=dict)
    events: dict[EventKey, Event] = field(default_factory=dict)
    keywords: dict[UUID, Keyword] = field(default_factory=dict)
    article_refs: RefMap[UUID] = field(default_factory=lambda: RefMap("A"))
    event_refs: RefMap[EventKey] = field(default_factory=lambda: RefMap("E"))
    to_process_ids: set[UUID] = field(default_factory=set)  # articles returned by this run's search
    existing_event_ids: set[UUID] = field(default_factory=set)  # events those articles already belong to
    same_batch_event_ids: set[EventKey] = field(default_factory=set)
    discarded_ids: set[UUID] = field(default_factory=set)
    uncertain_ids: set[UUID] = field(default_factory=set)
    groups: list[dict] = field(default_factory=list)
    updated_event_ids: set[EventKey] = field(default_factory=set)
    new_event_ids: set[str] = field(default_factory=set)
    failed_event_ids: set[EventKey] = field(default_factory=set)
    failed_events: list[dict] = field(default_factory=list)  # {"title", "error"} per failed event

    @property
    def changed_event_ids(self) -> set[EventKey]:
        return self.updated_event_ids | self.new_event_ids


def collect(state: PipelineState, settings: Settings, query_list: list[str], time_range: str, language: str,
            embedding_model: Optional[HuggingFaceEmbeddings], db: Database, logger: Logger) -> None:
    """Stage 1: search, fetch, embed and store articles; give each a short ref."""
    articles = collect_article_pipeline(
        search_api=settings.SEARCH_API,
        search_api_key=settings.search_api_key.get_secret_value(),
        query_list=query_list,
        time_range=time_range,
        language=language,
        embedding_model=embedding_model,
        logger=logger,
        db=db,
        fetch_concurrency=settings.FETCH_CONCURRENCY,
        fetch_per_host=settings.FETCH_PER_HOST,
        fetch_total_timeout=settings.FETCH_TOTAL_TIMEOUT_SECONDS,
    )
    state.articles.update(articles)
    state.to_process_ids = set(articles)
    for article_id in state.articles:
        state.article_refs.add(article_id)


def load_context(state: PipelineState, db: Database, logger: Logger) -> None:
    """Stage 2: load the events the new articles (and their similar stored articles) already belong to."""
    logger.info("Collecting similar articles and related events from db.")
    with db.connection() as conn:
        cursor = conn.cursor(row_factory=dict_row)
        new_articles = [state.articles[i] for i in state.to_process_ids]
        state.existing_event_ids = get_articles_events(cursor, new_articles, state.events, logger=logger)
        similar_ids = set()
        for article_id in state.to_process_ids:  # one HNSW lookup per new article
            similar_ids.update(get_similar_articles(cursor, article_id, state.articles, threshold=0.2, top_k=5,
                                                    logger=logger))
        get_articles_events(cursor, [state.articles[i] for i in similar_ids], state.events, logger=logger)

        # Existing events are returned even when their article group is skipped.
        # Load their keyword relationships so the API can serialize them fully.
        for event_id in state.existing_event_ids:
            get_event_keywords(cursor, state.events[event_id], state.keywords, logger=logger)
        # Any stored event may be updated in this run; its summary step starts from its current entities.
        load_event_entities(cursor, state.events.values())

    state.same_batch_event_ids.update(state.existing_event_ids)
    for event_id in state.events:
        state.event_refs.add(event_id)


def group(state: PipelineState, steps: PipelineSteps, background_tasks: Optional[BackgroundTasks],
          db: Database, logger: Logger) -> None:
    """Stage 3: group the new articles into candidate events; persist the agent's non-event verdicts."""
    logger.info("Starting articles grouping...")
    result = group_articles_by_event(state.to_process_ids, articles_dict=state.articles,
                                     article_refs=state.article_refs, step=steps.grouping,
                                     background_tasks=background_tasks, logger=logger)
    refs = state.article_refs

    for verdict in result.get("non_event_articles") or []:
        for article_id in refs.ids([verdict["article_ref"]], logger, "article"):
            state.discarded_ids.add(article_id)
            state.articles[article_id].discarded = True
            state.articles[article_id].discarded_reason = verdict.get("reason", "Unknown")
    if state.discarded_ids:
        with db.connection() as conn:
            mark_articles_discarded(conn, [state.articles[i] for i in state.discarded_ids], logger=logger)

    for event_group in result["event_groups"]:
        # Only articles not yet in an event and not discarded go on to resolution.
        article_ids = [i for i in refs.ids(event_group["article_refs"], logger, "article")
                       if not state.articles[i].event_ids and i not in state.discarded_ids]
        if not article_ids:
            logger.debug("Skipping event group %s because no eligible articles remain.", event_group["group_ref"])
            continue
        state.groups.append({**event_group, "article_ids": article_ids})

    state.uncertain_ids.update(refs.ids([a["article_ref"] for a in result.get("uncertain_articles") or []],
                                        logger, "article"))
    logger.info(f"Event grouping completed. {len(state.groups)} event groups, {len(state.discarded_ids)} "
                f"non-event articles, {len(state.uncertain_ids)} uncertain articles.")


def resolve(state: PipelineState, steps: PipelineSteps, background_tasks: Optional[BackgroundTasks],
            logger: Logger) -> None:
    """Stage 4: attach each group to an existing event or create a new one. Sequential on purpose: each group
    sees the events created for the groups before it (`same_batch_event_ids`)."""
    logger.info("Starting event resolution...")
    article_refs, event_refs = state.article_refs, state.event_refs
    for event_group in tqdm(state.groups, desc="Event Resolution"):
        similar_article_ids = set()
        for article_id in event_group["article_ids"]:
            similar_article_ids.update(state.articles[article_id].similar_article_ids)
        similar_event_ids = set()
        for similar_id in similar_article_ids:
            if similar_id in state.articles:
                similar_event_ids.update(state.articles[similar_id].event_ids)

        result = event_resolution(
            grouped_article_ids=event_group["article_ids"],
            similar_article_event_ids=similar_event_ids,
            same_batch_event_ids=state.same_batch_event_ids,
            articles_dict=state.articles,
            events_dict=state.events,
            article_refs=article_refs,
            event_refs=event_refs,
            step=steps.resolution,
            group_ref=event_group["group_ref"],
            background_tasks=background_tasks,
            logger=logger,
        )

        for match in result["match_candidate"]:
            event_id = event_refs.id(match["event_ref"])
            if event_id is None:
                logger.warning(f"LLM returned unknown event ref {match['event_ref']!r}; ignoring the match.")
                continue
            article_ids = article_refs.ids(match["article_refs"], logger, "article")
            if article_ids:
                state.updated_event_ids.add(event_id)
                state.events[event_id].new_article_ids.update(article_ids)

        for new_event in result["create_new"]:
            article_ids = article_refs.ids(new_event["article_refs"], logger, "article")
            if not article_ids:
                continue
            _new_event(state, new_event["event_title"], article_ids)

        state.uncertain_ids.update(article_refs.ids([a["article_ref"] for a in result["uncertain_articles"]],
                                                    logger, "article"))


def _new_event(state: PipelineState, title: str, article_ids: list[UUID]) -> None:
    new_event_id = f"new_event_{len(state.new_event_ids) + 1}"
    state.new_event_ids.add(new_event_id)
    state.events[new_event_id] = Event(title=title, article_ids=set(article_ids), new_article_ids=set(article_ids))
    state.event_refs.add(new_event_id, ref=new_event_id)  # the resolution prompts name these new_event_<n>
    state.same_batch_event_ids.add(new_event_id)  # later groups may join this event instead of creating it again


def resolve_uncertain(state: PipelineState, steps: PipelineSteps, enabled: bool,
                      background_tasks: Optional[BackgroundTasks], db: Database, logger: Logger) -> None:
    """Stage 4b: review the text of articles left uncertain, instead of dropping them."""
    placed = {i for e in state.events.values() for i in e.new_article_ids}
    pending = sorted((i for i in state.uncertain_ids
                      if i not in state.discarded_ids and i not in placed and not state.articles[i].event_ids),
                     key=str)
    if not pending:
        return
    if not enabled:
        logger.info(f"{len(pending)} uncertain articles left out (UNCERTAIN_RESOLUTION_ENABLED is off).")
        return

    similar_event_ids = set()
    for article_id in pending:
        for similar_id in state.articles[article_id].similar_article_ids:
            if similar_id in state.articles:
                similar_event_ids.update(state.articles[similar_id].event_ids)

    article_refs, event_refs = state.article_refs, state.event_refs
    still, discarded = 0, []
    for index, start in enumerate(range(0, len(pending), ARTICLES_PER_CALL), start=1):
        batch = pending[start:start + ARTICLES_PER_CALL]
        # Rebuilt per call: events created by the previous call are candidates for this one.
        candidates = sorted(state.same_batch_event_ids | similar_event_ids, key=str)
        result = resolve_uncertain_articles(batch, candidates, state.articles, state.events, article_refs,
                                            event_refs, steps.uncertain, score_ref=f"U{index}",
                                            background_tasks=background_tasks, logger=logger)
        for match in result["match_candidate"]:
            event_id = event_refs.id(match["event_ref"])
            if event_id is None or event_id not in candidates:  # only events offered in this call
                logger.warning(f"LLM returned unknown event ref {match['event_ref']!r}; ignoring the match.")
                continue
            article_ids = [i for i in article_refs.ids(match["article_refs"], logger, "article") if i in batch]
            if article_ids:
                state.updated_event_ids.add(event_id)
                state.events[event_id].new_article_ids.update(article_ids)
        for new_event in result["create_new"]:
            article_ids = [i for i in article_refs.ids(new_event["article_refs"], logger, "article") if i in batch]
            if article_ids:
                _new_event(state, new_event["event_title"], article_ids)
        for verdict in result["non_event_articles"]:
            for article_id in article_refs.ids([verdict["article_ref"]], logger, "article"):
                if article_id in batch:
                    article = state.articles[article_id]
                    article.discarded, article.discarded_reason = True, verdict["reason"]
                    state.discarded_ids.add(article_id)
                    discarded.append(article)
        still += len(result["still_uncertain"])
    if discarded:
        with db.connection() as conn:
            mark_articles_discarded(conn, discarded, logger=logger)
    logger.info(f"Uncertain articles: {len(pending)} reviewed, {len(discarded)} not events, {still} still uncertain "
                f"(left out).")


def process_events(state: PipelineState, steps: PipelineSteps, tokenizer: TokenizerWrapper,
                   embedding_model: Optional[HuggingFaceEmbeddings], background_tasks: Optional[BackgroundTasks],
                   db: Database, concurrency: int, logger: Logger) -> None:
    """Stages 5 and 6 for each new or updated event: summarize and store it, then match its keywords.

    Up to `concurrency` events run at once, each on its own connections (Phase 3 model). A failed event is
    logged with the trace id and left out of the response; the other events go on."""
    logger.info(f"Summarizing and tagging {len(state.changed_event_ids)} events, {concurrency} at a time...")
    trace_id = get_client().get_current_trace_id()

    def process(event_id: EventKey) -> None:
        event_ref = state.event_refs.ref(event_id)
        try:
            event_summary(event_id=event_id, event_dict=state.events, articles_dict=state.articles,
                          event_ref=event_ref, step=steps.summary, db=db, background_tasks=background_tasks,
                          tokenizer=tokenizer, embedding_model=embedding_model, logger=logger)
            match_keywords_to_event(event_id=event_id, event_dict=state.events, keywords_dict=state.keywords,
                                    event_ref=event_ref, step=steps.keywords, db=db,
                                    background_tasks=background_tasks, logger=logger)
        except Exception as e:
            state.failed_event_ids.add(event_id)
            state.failed_events.append({"title": state.events[event_id].title, "error": f"{type(e).__name__}: {e}"})
            logger.exception(f"Event {event_ref} failed (trace {trace_id}); it is left out of the response.")

    with ThreadPoolExecutor(max_workers=max(1, concurrency), thread_name_prefix="event") as pool:
        # Each task runs in its own copy of the context, so its Langfuse spans join this build's trace.
        futures = [pool.submit(contextvars.copy_context().run, process, event_id)
                   for event_id in sorted(state.changed_event_ids, key=str)]
        for _ in tqdm(as_completed(futures), total=len(futures), desc="Event summary + keywords"):
            pass
    logger.info(f"Event summary and keyword matching completed; {len(state.failed_event_ids)} events failed.")


def output(state: PipelineState, logger: Logger) -> list[Event]:
    """The stored, summarized events this run touched (including existing events of the new articles)."""
    events = []
    for event_id in state.existing_event_ids | state.changed_event_ids:
        if event_id in state.failed_event_ids:
            continue
        event = state.events.get(event_id)
        if event is None:
            logger.error(f"Event with ID {event_id} not found.")
            continue
        missing = [name for name, ok in (
            ("id", event.id is not None), ("title", bool(event.title)), ("summary", event.summary is not None),
            ("published_at_range", event.published_at_range is not None),
            ("importance_score", event.importance_score is not None),
        ) if not ok]
        if missing:
            logger.error(f"Event {event_id} is left out of the response; missing: {', '.join(missing)}.")
        else:
            events.append(event)
    return events


@dataclass
class BuildResult:
    events: list[Event]
    failed_events: list[dict]  # events left out of `events` because their summary or keyword step failed


def article_event_pipeline(*args, **kwargs) -> list[Event]:
    """The build behind POST /v1/events:build: the stored, summarized events (see `build`)."""
    return build(*args, **kwargs).events


def build(
    settings: Settings,
    query_list: list[str],
    time_range: Literal["pd", "pw", "pm", "py"],
    language: str,
    background_tasks: Optional[BackgroundTasks] = None,
    tokenizer: Optional[TokenizerWrapper] = None,
    embedding_model: Optional[HuggingFaceEmbeddings] = None,
    logger: Optional[Logger] = None,
    db: Optional[Database] = None,
) -> BuildResult:
    """Run one build. `db` is the API's connection pool; without one, each unit of work opens a connection."""
    if logger is None:
        logger = get_logger(__name__, log_level=settings.LOG_LEVEL)
    logger.info("Pipeline started.")

    steps = PipelineSteps.from_settings(settings)
    if not tokenizer:
        tokenizer = TokenizerWrapper(settings.EVENT_SUMMARY_AGENT_MODEL, settings.EVENT_SUMMARY_AGENT_SOURCE, logger)
    state = PipelineState()
    db = db or DirectDatabase()

    collect(state, settings, query_list, time_range, language, embedding_model, db, logger)
    if not state.to_process_ids:
        logger.warning("No articles retrieved from the search API.")
        return BuildResult(events=[], failed_events=[])
    load_context(state, db, logger)
    group(state, steps, background_tasks, db, logger)
    resolve(state, steps, background_tasks, logger)
    resolve_uncertain(state, steps, settings.UNCERTAIN_RESOLUTION_ENABLED, background_tasks, db, logger)
    process_events(state, steps, tokenizer, embedding_model, background_tasks, db, settings.EVENT_CONCURRENCY, logger)

    events = output(state, logger)
    logger.info(f"Pipeline completed. {len(events)} events generated.")
    return BuildResult(events=events, failed_events=list(state.failed_events))
