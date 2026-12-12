from pydantic import BaseModel, Field, PlainSerializer
from typing import Any, Annotated
from datetime import datetime, timezone
from uuid import UUID

from ..domain import Event

def _to_utc_z(v: Any) -> Any:
    if isinstance(v, datetime):
        if v.tzinfo is None:
            v = v.replace(tzinfo=timezone.utc)
        return v.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")

SerializeDt = Annotated[datetime, PlainSerializer(_to_utc_z, when_used = "json")]  # Define a type alias for datetime with a validator

class ArticleShow(BaseModel):
    title: str = Field(..., description="The title of the article")
    link: str = Field(..., description="The link to the article")
    snippet: str | None = Field(None, description="A snippet of the article")
    published_at: SerializeDt | None = Field(None, description="The publication timestamp of the article")
    source: str | None = Field(None, description="The source of the article")

class KeywordShow(BaseModel):
    label: str = Field(..., description="The label of the keyword")
    path: list[str] = Field(..., description="The path of the keyword")

class EventShow(BaseModel):
    # event_id: UUID = Field(..., description="The UUID of the event")
    title: str = Field(..., description="The title of the event")
    summary: str = Field(..., description="The summary of the event")
    published_at_range: tuple[SerializeDt, SerializeDt] = Field(..., description="The published range of the event")
    importance_score: float = Field(..., description="The importance score of the event")
    keywords: list[KeywordShow] = Field(..., description="The keywords and their paths associated with the event")
    articles: list[ArticleShow] = Field(..., description="The articles associated with the event")

class EventResponse(BaseModel):
    events: list[EventShow] = Field(..., description="The list of events returned in the response")


# Stored events (GET /v1/events, GET /v1/events/{id}) carry their id so a client can open one. The build
# response (POST /v1/events:build, the DAG's contract) keeps EventShow unchanged.
class StoredEventShow(EventShow):
    id: UUID = Field(..., description="The event's id, for GET /v1/events/{id}")


class StoredEventResponse(BaseModel):
    events: list[StoredEventShow] = Field(..., description="Stored events, newest last-published first")


class KeywordNode(BaseModel):
    source_id: str = Field(..., description="The keyword's IPTC media-topic id, e.g. medtop:20000002; the events filter")
    label: str
    parent_source_id: str | None = Field(None, description="The parent's source_id; None for a root")
    depth: int = Field(..., description="1 for a root")
    path: list[str] = Field(..., description="Labels from the root to this keyword")
    event_count: int = Field(..., description="Stored events tagged with this keyword or one below it")

def _keyword_path(keyword) -> list[str]:
    if not keyword.path_str:
        return [keyword.label]
    return [part.strip() for part in keyword.path_str.split(">")]


def _event_fields(event: Event) -> dict:
    keywords = sorted(event.keywords.values(), key=lambda pair: pair[1], reverse=True)
    return {
            "title": event.title,
            "summary": event.summary,
            "published_at_range": event.published_at_range,
            "importance_score": event.importance_score,
            "keywords": [KeywordShow(label=k.label, path=_keyword_path(k)) for k, _ in keywords],
            "articles": [
                ArticleShow(title=a.title, link=a.link, snippet=a.snippet, published_at=a.published_at,
                            source=a.source)
                for a in event.articles.values()
            ],
        }


def build_event_response(events: list[Event]) -> EventResponse:
    """Serialize pipeline events. Keywords are listed by relevance, highest first."""
    return EventResponse(events=[_event_fields(event) for event in events])


def stored_event_show(event: Event) -> StoredEventShow:
    return StoredEventShow(id=event.id, **_event_fields(event))


def build_keyword_nodes(rows: list[dict]) -> list[KeywordNode]:
    return [KeywordNode(source_id=r["source_id"], label=r["label"], parent_source_id=r["parent_source_id"],
                        depth=r["depth"], path=[p.strip() for p in (r["path_str"] or r["label"]).split(">")],
                        event_count=r["event_count"]) for r in rows]
