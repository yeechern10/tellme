from pydantic import BaseModel, Field, model_validator
from typing import List


class MatchedKeyword(BaseModel):
    keyword_ref: str = Field(description="The reference ID of the matched keyword, e.g. 'K_1', 'K_2'")
    relevance_score: float = Field(ge=0.0, le=1.0, description="The relevance score of the matched keyword to the event, from 0.0 to 1.0")
    reason: str = Field(description="A brief explanation based on the event and keyword definition, e.g. 'directly mentioned in title', 'related to event summary'")

class EventKeywordMatchingAgentResult(BaseModel):
    keyword_matches: List[MatchedKeyword] = Field(default_factory=list, description="A list of matched keywords with their reference IDs, relevance scores, and reasons for matching.")
    
class EventKeywordMatchingJudgerResult(BaseModel):
    score_calibration: float = Field(ge=0.0, le=1.0, description="The calibration of the score, from 0.0 to 1.0")
    relevance_accuracy: float = Field(ge=0.0, le=1.0, description="The accuracy of the relevance scores, from 0.0 to 1.0")
    incidental_control: float = Field(ge=0.0, le=1.0, description="The control over incidental matches, from 0.0 to 1.0")
    hierarchy_specificity: float = Field(ge=0.0, le=1.0, description="The specificity of the hierarchy, from 0.0 to 1.0")
    candidate_coverage: float = Field(ge=0.0, le=1.0, description="The coverage of candidate keywords, from 0.0 to 1.0")
    reason_fidelity: float = Field(ge=0.0, le=1.0, description="The fidelity of the reasons for matching, from 0.0 to 1.0")
    summary: str = Field(description="One or two sentences describing the most important issue, or stating that no material issue was found.")
    
    overall_score: float = Field(default=None, ge=0.0, le=1.0, description="Overall score between 0.0 and 1.0.")
    
    @model_validator(mode='after')
    def compute_overall_score(cls, values):
        # Compute the overall score as the average of all dimension scores
        dimension_scores = [
            values.get('score_calibration'),
            values.get('relevance_accuracy'),
            values.get('incidental_control'),
            values.get('hierarchy_specificity'),
            values.get('candidate_coverage'),
            values.get('reason_fidelity')
        ]
        
        # Filter out None values in case any dimension score is missing
        valid_scores = [score for score in dimension_scores if score is not None]
        
        if valid_scores:
            overall_score = sum(valid_scores) / len(valid_scores)
        else:
            overall_score = None
        
        values['overall_score'] = overall_score
        return values