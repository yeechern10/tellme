from typing import Literal, Optional, List, Any, Annotated
from uuid import UUID
from pydantic import Field, ConfigDict, BeforeValidator
from pydantic.dataclasses import dataclass
from datetime import datetime
import json

# This function is used to parse the embedding field from a string to a list of floats. It is used in the Pydantic models to ensure that the embedding field is always a list of floats, even if it is stored as a string in the database.
def _parse_embedding(v: Any) -> Any:
    if hasattr(v, "to_list"):  # pgvector.Vector from the pgvector adapter
        return v.to_list()
    if hasattr(v, "tolist"):  # numpy array
        return v.tolist()
    if isinstance(v, str):
        try:
            return json.loads(v)
        except json.JSONDecodeError:
            return [float(x) for x in v.strip("{}[]").split(",") if x.strip()]
    return v

Embedding = Annotated[List[float], BeforeValidator(_parse_embedding)]  # Define a type alias for embedding with a validator


@dataclass(slots=True, config=ConfigDict(extra="ignore"))  # Ignore extra fields not defined in the model
class Keyword:
    # required fields
    label: Annotated[str, Field(description="The label of the keyword")]

    # optional fields
    id: Optional[UUID] = Field(None, description="The UUID of the keyword")
    source_id: Optional[str] = Field(None, description="The source ID of the keyword")
    definition: Optional[str] = Field(None, description="The definition of the keyword")
    parent_id: Optional[UUID] = Field(None, description="The parent UUID of the keyword")
    synonyms: Annotated[list[str], BeforeValidator(lambda v: [] if v is None else v)] = Field(default_factory=list, description="The synonyms of the keyword")
    keyword_type: Optional[Literal["iptc_media_topic", "location", "custom"]] = Field(None, description="The type of the keyword")
    embedding: Optional[Embedding] = Field(None, description="The embedding of the keyword")
    path: Optional[str] = Field(None, description="The hierarchical path of the keyword in ltree format")
    created_at: Optional[datetime] = Field(None, description="The creation timestamp of the keyword")
    last_updated: Optional[datetime] = Field(None, description="The last updated timestamp of the keyword")
    embedded: bool = Field(False, description="Whether the keyword has been embedded")
    parent_source_id: Optional[str] = Field(None, description="The parent source ID of the keyword")
    children: set[UUID] = Field(default_factory=set, description="The children UUIDs of the keyword")
    children_source_ids: Optional[list[str]] = Field(None, description="The children source IDs of the keyword")
    path_str: Optional[str] = Field(None, description="The hierarchical path of the keyword in human-readable format, e.g. 'Parent > Child > Subchild'")
    
@dataclass(slots=True, config=ConfigDict(extra="ignore"))  # Ignore extra fields not defined in the model
class Article:
    # required fields
    title: Annotated[str, Field(description="The title of the article")]
    link: Annotated[str, Field(description="The link to the article")]
    
    # optional fields
    id: Optional[UUID] = Field(None, description="The UUID of the article")
    snippet: Optional[str] = Field(None, description="A snippet of the article")
    published_at: Optional[datetime] = Field(None, description="The publication timestamp of the article")
    source: Optional[str] = Field(None, description="The source of the article")
    article_language: Optional[str] = Field(None, description="The language of the article")
    article_type: Optional[str] = Field(None, description="The type of the article")
    content: Optional[str] = Field(None, description="The full content of the article")
    content_status: Optional[Literal["pending", "completed", "failed"]] = Field("pending", description="The status of the requesting article content")
    content_error: Optional[str] = Field(None, description="The error message if the content request failed")
    embedding: Optional[Embedding] = Field(None, description="The embedding of the article")
    created_at: Optional[datetime] = Field(None, description="The creation timestamp of the article")
    last_updated: Optional[datetime] = Field(None, description="The last updated timestamp of the article")
    embedded: bool = Field(False, description="Whether the article has been embedded")
    event_ids: set[UUID] = Field(default_factory=set, description="The UUIDs of the events associated with the article")
    discarded: bool = Field(False, description="Whether the article has been discarded during event detection")
    discarded_reason: Optional[str] = Field(None, description="The reason why the article was discarded during event detection")
    similar_article_ids: set[UUID] = Field(default_factory=set, description="The UUIDs of the similar articles associated with the article")


@dataclass(slots=True, config=ConfigDict(extra="ignore"))
class Location:
    """An ISO 3166-1 country ('US') or ISO 3166-2 subdivision ('US-CA')."""
    code: Annotated[str, Field(description="ISO code: 'US' or 'US-CA'")]
    name: Annotated[str, Field(description="Display name")]
    kind: Literal["country", "subdivision"]
    country_code: Annotated[str, Field(description="The country's ISO 3166-1 alpha-2 code")]
    parent_code: Optional[str] = Field(None, description="The country's code for a subdivision; None for a country")
    subdivision_type: Optional[str] = Field(None, description="e.g. 'State', 'Province'")


@dataclass(slots=True, config=ConfigDict(extra="ignore"))
class Company:
    name: Annotated[str, Field(description="The canonical company name")]
    id: Optional[UUID] = Field(None, description="The UUID of the company")
    normalized_name: Optional[str] = Field(None, description="normalize_company_name(name)")
    aliases: Annotated[list[str], BeforeValidator(lambda v: [] if v is None else v)] = Field(default_factory=list)
    ticker: Optional[str] = Field(None, description="The stock ticker, if known")


@dataclass(slots=True, config=ConfigDict(extra="ignore"))  # Ignore extra fields not defined in the model
class Event:
    # required fields
    title: Annotated[str, Field(description="The title of the event")]

    # optional fields
    id: Optional[UUID] = Field(None, description="The UUID of the event")
    summary: Optional[str] = Field(None, description="The summary of the event")
    published_at_range_start: Optional[datetime] = Field(None, description="The time of the event first published")
    published_at_range_end: Optional[datetime] = Field(None, description="The time of the event last published")
    confidence_score: Optional[float] = Field(None, description="The confidence score of the event")
    importance_score: Optional[float] = Field(None, description="The importance score of the event")
    embedding: Optional[Embedding] = Field(None, description="The embedding of the event")
    created_at: Optional[datetime] = Field(None, description="The creation timestamp of the event")
    last_updated: Optional[datetime] = Field(None, description="The last updated timestamp of the event")
    embedded: bool = Field(False, description="Whether the event has been embedded")
    article_ids: set[UUID] = Field(default_factory=set, description="The UUIDs of the articles associated with the event")
    articles: dict[UUID, Article] = Field(default_factory=dict, description="The articles associated with the event")
    new_article_ids: set[UUID] = Field(default_factory=set, description="The UUIDs of the new articles assigned to the event")
    keywords: dict[UUID, tuple[Keyword, float]] = Field(default_factory=dict, description="The keywords associated with the event and their relevance scores")
    locations: dict[str, Location] = Field(default_factory=dict, description="Where the event happens, by ISO code")
    companies: dict[UUID, Company] = Field(default_factory=dict, description="Companies involved in the event")

    @property
    def published_at_range(self) -> Optional[tuple[datetime, datetime]]:
        if self.published_at_range_start and self.published_at_range_end:
            return (self.published_at_range_start, self.published_at_range_end)
        return None
