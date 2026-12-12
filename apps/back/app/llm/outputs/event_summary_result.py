from pydantic import BaseModel, Field
from typing import List, Optional


class EventLocation(BaseModel):
    country_code: str = Field(description="ISO 3166-1 alpha-2 code of the country, e.g. 'US'.")
    subdivision_code: Optional[str] = Field(
        None,
        description="ISO 3166-2 code of the state or province, e.g. 'US-CA', or null for the country as a whole.",
    )
    name: str = Field(description="The place's name as a reader would know it.")


class EventCompany(BaseModel):
    name: str = Field(min_length=1, description="The company's common canonical name, e.g. 'Nvidia'.")
    aliases: List[str] = Field(default_factory=list, description="Other names the articles use for the company.")
    ticker: Optional[str] = Field(None, description="The main stock ticker, only if the articles state it.")


class EventSummaryAgentResult(BaseModel):
    event_title: str = Field(
        description="The supplied event title, preserved unless the articles clearly support a more accurate concise title.",
    )
    summary: str = Field(
        min_length=1,
        description="A concise, factual, self-contained summary of the event.",
    )
    confidence_score: float = Field(
        ge=0.0,
        le=1.0,
        description="Confidence from 0.0 to 1.0 that the summary is supported by the supplied evidence.",
    )
    importance_score: float = Field(
        ge=0.0,
        le=1.0,
        description="General public significance of the event from 0.0 to 1.0, based only on the supplied evidence.",
    )
    limitations: List[str] = Field(
        default_factory=list,
        description="Limitations of the supplied evidence that may affect the summary, confidence, or importance scores.",
    )
    # Prompt v1.1.0 and later. None (prompt v1.0.0) leaves the event's stored locations and companies alone.
    locations: Optional[List[EventLocation]] = Field(
        None,
        description="The complete list of places where the event happens or that it directly affects.",
    )
    companies: Optional[List[EventCompany]] = Field(
        None,
        description="The complete list of companies that act in or are the subject of the event.",
    )
