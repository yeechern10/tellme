from typing import List, Literal

from pydantic import BaseModel, Field, model_validator


class UncertainMatch(BaseModel):
    event_ref: str = Field(description="Ref of the candidate event the articles report on, e.g. 'E_2'.")
    article_refs: List[str]
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: str


class UncertainCreateNew(BaseModel):
    event_title: str
    article_refs: List[str]
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: str


class UncertainNonEvent(BaseModel):
    article_ref: str
    reason: Literal[
        "opinion",
        "analysis_without_new_event",
        "evergreen",
        "service_or_how_to",
        "review_or_promotion",
        "no_identifiable_event",
    ]


class StillUncertain(BaseModel):
    article_ref: str
    reason: str


class UncertainResolutionAgentResult(BaseModel):
    match_candidate: List[UncertainMatch] = Field(default_factory=list)
    create_new: List[UncertainCreateNew] = Field(default_factory=list)
    non_event_articles: List[UncertainNonEvent] = Field(default_factory=list)
    still_uncertain: List[StillUncertain] = Field(default_factory=list)

    @model_validator(mode="after")
    def _not_all_empty(self):
        if not (self.match_candidate or self.create_new or self.non_event_articles or self.still_uncertain):
            raise ValueError("model returned an empty result; likely failed to process input")
        return self
