"""The chat agent's tools. Every result is a JSON string with refs (`E_n`, `A_n`, `J_n`), never database ids
(hard constraint); a tool that cannot do its job returns {"error": ...} instead of raising."""

import json
from dataclasses import dataclass, field
from datetime import datetime
from logging import Logger
from typing import Any, Callable, Literal, Optional
from uuid import UUID

from langchain_core.tools import BaseTool, tool
from psycopg.rows import dict_row

from ..core.config import Settings
from ..core.interest_import import follow as follow_topic
from ..core.interest_import import import_interests as import_interest_text
from ..core.interest_import import resolve
from ..core.interests import resolve_company, resolve_keyword, resolve_location
from ..db import users as db_users
from ..db.retrieve import get_locations, get_stored_event
from ..db.search import search_articles as db_search_articles
from ..db.search import search_events as db_search_events
from ..llm.embedding import embed_texts
from ..schemas import EventRequest
from .refs import ConversationRefs

SUMMARY_CHARS = 600
TopicType = str  # "keyword", "location" or "company"; checked in the tool so a bad value is an error result


@dataclass
class ChatContext:
    db: Any
    user_id: UUID
    conversation_id: UUID
    settings: Settings
    embedding_model: Any
    jobs: Any  # JobRunner-like: submit(request, user_id, source, conversation_id)
    logger: Logger
    user_language: Optional[str] = None
    cited: list[str] = field(default_factory=list)  # refs handed to the model this turn
    started_job: Optional[UUID] = None


def _date(value: Optional[datetime]) -> Optional[str]:
    return value.isoformat() if value else None


def _parse_date(value: Optional[str]) -> Optional[datetime]:
    return datetime.fromisoformat(value) if value else None


def _clamp(limit: Optional[int]) -> int:
    return max(1, min(10, int(limit or 5)))


def event_json(event, ref: str) -> dict:
    return {"ref": ref, "title": event.title, "summary": (event.summary or "")[:SUMMARY_CHARS],
            "start": _date(event.published_at_range_start), "end": _date(event.published_at_range_end),
            "importance": event.importance_score,
            "locations": [loc.name for loc in event.locations.values()],
            "companies": [c.name for c in event.companies.values()]}


def _label(cursor, topic_type: str, key) -> str:
    if topic_type == "location":
        return get_locations(cursor, [key])[key].name
    table, column = ("companies", "name") if topic_type == "company" else ("keywords", "label")
    cursor.execute(f"SELECT {column} AS label FROM {table} WHERE id = %s", (key,))
    return cursor.fetchone()["label"]


def make_tools(ctx: ChatContext) -> list[BaseTool]:
    def run(name: str, fn: Callable[[Any], dict]) -> str:
        """Run `fn(cursor)` in its own connection and transaction; any failure becomes {"error": ...}."""
        try:
            with ctx.db.connection() as conn:
                return json.dumps(fn(conn.cursor(row_factory=dict_row)), default=str)
        except Exception as e:  # the model gets a short error; the log gets the traceback
            ctx.logger.exception(f"Chat tool {name} failed.")
            return json.dumps({"error": f"{name} failed: {type(e).__name__}"})

    def cite(refs: ConversationRefs, kind: str, target_id: UUID) -> str:
        ref = refs.ref(kind, target_id)
        if ref not in ctx.cited:
            ctx.cited.append(ref)
        return ref

    def embed(text: str) -> list[float]:
        return embed_texts([text], ctx.embedding_model)[0]

    @tool
    def search_events(query: str, since: Optional[str] = None, until: Optional[str] = None,
                      location: Optional[str] = None, company: Optional[str] = None,
                      keyword: Optional[str] = None, limit: int = 5) -> str:
        """Search stored news events by meaning. Optional filters: since/until (ISO dates), location (country or
        region name or ISO code; a country includes its regions), company (name), keyword (topic words).
        Returns events with refs like E_1, newest knowledge first by relevance."""
        def go(cur):
            filters: dict = {}
            if location:
                filters["location"] = resolve_location(cur, location)
                if filters["location"] is None:
                    return {"error": f"unknown location {location!r}"}
            if company:
                filters["company_id"] = resolve_company(cur, company, create=False)
                if filters["company_id"] is None:
                    return {"error": f"no stored events name the company {company!r}"}
            if keyword:
                filters["keyword_id"] = resolve_keyword(cur, keyword, ctx.embedding_model,
                                                        ctx.settings.INTEREST_KEYWORD_MIN_SIMILARITY)
                if filters["keyword_id"] is None:
                    return {"error": f"no topic matches {keyword!r}; search without the keyword filter"}
            events = db_search_events(cur, embed(query), _clamp(limit), since=_parse_date(since),
                                      until=_parse_date(until), **filters)
            refs = ConversationRefs(cur, ctx.conversation_id)
            return {"events": [event_json(e, cite(refs, "event", e.id)) for e in events]}
        return run("search_events", go)

    @tool
    def get_event(ref: str) -> str:
        """Details of one event by its ref (E_n): summary, topics, places, companies and its articles with
        links."""
        def go(cur):
            found = ConversationRefs(cur, ctx.conversation_id).resolve(ref)
            if found is None or found[0] != "event":
                return {"error": f"unknown ref {ref}"}
            event = get_stored_event(cur, found[1])
            if event is None:
                return {"error": f"event {ref} no longer exists"}
            body = event_json(event, ref.strip())
            body["summary"] = event.summary or ""
            body["keywords"] = [keyword.label for keyword, _ in event.keywords.values()]
            body["articles"] = [{"title": a.title, "source": a.source, "date": _date(a.published_at), "link": a.link}
                                for a in event.articles.values()]
            if ref.strip() not in ctx.cited:
                ctx.cited.append(ref.strip())
            return body
        return run("get_event", go)

    @tool
    def search_articles(query: str, since: Optional[str] = None, limit: int = 5) -> str:
        """Search stored news articles by meaning. Returns articles with refs like A_1, their links, and the ref
        of the event each belongs to (event_ref)."""
        def go(cur):
            rows = db_search_articles(cur, embed(query), _clamp(limit), since=_parse_date(since))
            refs = ConversationRefs(cur, ctx.conversation_id)
            return {"articles": [{"ref": refs.ref("article", r["id"]), "title": r["title"], "source": r["source"],
                                  "date": _date(r["published_at"]), "link": r["link"], "snippet": r["snippet"],
                                  "event_ref": cite(refs, "event", r["event_id"]) if r["event_id"] else None}
                                 for r in rows]}
        return run("search_articles", go)

    @tool
    def follow(type: TopicType, name: str) -> str:
        """Add a topic to the user's followed list. Only when the user explicitly asks (e.g. "add Nvidia to my
        list"). type: keyword (a news topic), location (country or region), or company."""
        def go(cur):
            if type not in ("keyword", "location", "company"):
                return {"error": f"unknown type {type!r}"}
            key = resolve(cur, type, name, ctx.embedding_model, ctx.settings.INTEREST_KEYWORD_MIN_SIMILARITY)
            if key is None:
                return {"error": f"no {type} matches {name!r}"}
            follow_topic(cur, ctx.user_id, type, key)
            return {"ok": True, "label": _label(cur, type, key)}
        return run("follow", go)

    @tool
    def unfollow(type: TopicType, name: str) -> str:
        """Remove a topic from the user's followed list. Only when the user explicitly asks."""
        def go(cur):
            if type == "company":
                key = resolve_company(cur, name, create=False)
            elif type in ("keyword", "location"):
                key = resolve(cur, type, name, ctx.embedding_model, ctx.settings.INTEREST_KEYWORD_MIN_SIMILARITY)
            else:
                return {"error": f"unknown type {type!r}"}
            if key is None:
                return {"error": f"no {type} matches {name!r}"}
            {"company": db_users.unsubscribe_company, "location": db_users.unsubscribe_location,
             "keyword": db_users.unsubscribe_keyword}[type](cur, ctx.user_id, key)
            return {"ok": True, "label": _label(cur, type, key)}
        return run("unfollow", go)

    @tool
    def start_news_search(queries: list[str], time_range: Literal["pd", "pw"] = "pd") -> str:
        """Search the web for fresh news and build events from it (paid, takes about 2 minutes). Use only when
        search_events found nothing relevant. queries: 1-3 short search queries; time_range: pd (past day) or
        pw (past week)."""
        def go(cur):
            wanted = [q.strip() for q in queries if q and q.strip()][:ctx.settings.CHAT_BUILD_MAX_QUERIES]
            if not wanted:
                return {"error": "give 1 to 3 search queries"}
            if ctx.jobs is None:
                return {"error": "news search is not available right now"}
            limit = ctx.settings.CHAT_BUILDS_PER_USER_PER_DAY
            if ctx.jobs.count_recent(ctx.user_id, "chat", 24) >= limit:
                return {"error": f"daily limit reached: {limit} news searches per day; try again tomorrow"}
            request = EventRequest(query_list=wanted, time_range=time_range if time_range in ("pd", "pw") else "pd",
                                   language=ctx.user_language or "en")
            job, created = ctx.jobs.submit(request, ctx.user_id, source="chat", conversation_id=ctx.conversation_id)
            ref = ConversationRefs(cur, ctx.conversation_id).ref("job", job["id"])
            if not created:
                return {"job": ref, "status": job["status"],
                        "note": "the same search is already running; search the stored events again later"}
            ctx.started_job = job["id"]
            return {"job": ref, "status": job["status"], "note": "takes about 2 minutes; you will get a note when "
                                                                 "it finishes"}
        return run("start_news_search", go)

    @tool
    def import_interests(text: str) -> str:
        """Import a pasted TELLME-INTERESTS v1 block: follows every company, location and topic in it."""
        def go(cur):
            try:
                return {"items": import_interest_text(cur, ctx.user_id, text, ctx.embedding_model,
                                                      ctx.settings.INTEREST_KEYWORD_MIN_SIMILARITY)}
            except ValueError as e:
                return {"error": str(e)}
        return run("import_interests", go)

    return [search_events, get_event, search_articles, follow, unfollow, start_news_search, import_interests]
