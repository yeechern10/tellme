from pydantic import BaseModel, Field, model_validator
from typing import List, Literal

class MatchCandidate(BaseModel):
    event_ref: str
    decision: Literal["match_similar_article_event", "match_same_batch"]
    article_refs: List[str]
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: str


class CreateNew(BaseModel):
    temporary_event_id: str
    event_title: str
    article_refs: List[str]
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: str


class UncertainArticle(BaseModel):
    article_ref: str
    reason: str


class EventResolutionAgentResult(BaseModel):
    match_candidate: List[MatchCandidate] = Field(default_factory=list)
    create_new: List[CreateNew] = Field(default_factory=list)
    uncertain_articles: List[UncertainArticle] = Field(default_factory=list)
    
    @model_validator(mode="after")
    def _not_all_empty(self):
        if not (self.match_candidate or self.create_new or self.uncertain_articles):
            raise ValueError("model returned an empty result; likely failed to process input")
        return self
    
class EventResolutionJudgerResult(BaseModel):
    match_accuracy: float = Field(ge=0.0, le=1.0, description="Overall score between 0.0 and 1.0.")
    create_accuracy: float = Field(ge=0.0, le=1.0, description="Overall score between 0.0 and 1.0.")
    separation_quality: float = Field(ge=0.0, le=1.0, description="Overall score between 0.0 and 1.0.")
    ambiguity_handling: float = Field(ge=0.0, le=1.0, description="Overall score between 0.0 and 1.0.")
    uncertain_appropriateness: float = Field(ge=0.0, le=1.0, description="Overall score between 0.0 and 1.0.")
    title_fidelity: float = Field(ge=0.0, le=1.0, description="Overall score between 0.0 and 1.0.")
    evidence_fidelity: float = Field(ge=0.0, le=1.0, description="Overall score between 0.0 and 1.0。")
    summary: str = Field(default='null', description="One or two sentences on the most important issue, if any.")
    
    overall_score: float = Field(default=None, ge=0.0, le=1.0, description="Overall score between 0.0 and 1.0.")
    
    @model_validator(mode='after')
    def compute_overall_score(cls, values):
        # Compute the overall score as the average of all dimension scores
        dimension_scores = [
            values.get('match_accuracy'),
            values.get('create_accuracy'),
            values.get('separation_quality'),
            values.get('ambiguity_handling'),
            values.get('uncertain_appropriateness'),
            values.get('title_fidelity'),
            values.get('evidence_fidelity')
        ]
        
        # Filter out None values in case any dimension score is missing
        valid_scores = [score for score in dimension_scores if score is not None]
        
        if valid_scores:
            overall_score = sum(valid_scores) / len(valid_scores)
        else:
            overall_score = None
        
        values['overall_score'] = overall_score
        return values