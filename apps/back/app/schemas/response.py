from pydantic import BaseModel, Field, PlainSerializer
from typing import Any, Annotated
from datetime import datetime, timezone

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

def _keyword_path(keyword) -> list[str]:
    if not keyword.path_str:
        return [keyword.label]
    return [part.strip() for part in keyword.path_str.split(">")]


def build_event_response(events: list[Event]) -> EventResponse:
    """Serialize pipeline events. Keywords are listed by relevance, highest first."""
    shown = []
    for event in events:
        keywords = sorted(event.keywords.values(), key=lambda pair: pair[1], reverse=True)
        shown.append({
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
        })
    return EventResponse(events=shown)
