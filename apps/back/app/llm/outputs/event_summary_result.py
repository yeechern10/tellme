from pydantic import BaseModel, Field, model_validator
from typing import List, Optional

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
    
class EventSummaryJudgerResult(BaseModel):
    factual_grounding: float = Field(ge=0.0, le=1.0, description="Overall score between 0.0 and 1.0.")
    material_completeness: float = Field(ge=0.0, le=1.0, description="Overall score between 0.0 and 1.0.")
    concision_and_readability: float = Field(ge=0.0, le=1.0, description="Overall score between 0.0 and 1.0.")
    existing_summary_handling: float = Field(ge=0.0, le=1.0, description="Overall score between 0.0 and 1.0.")
    confidence_calibration: float = Field(ge=0.0, le=1.0, description="Overall score between 0.0 and 1.0.")
    importance_calibration: float = Field(ge=0.0, le=1.0, description="Overall score between 0.0 and 1.0.")
    title_fidelity: float = Field(ge=0.0, le=1.0, description="Overall score between 0.0 and 1.0.")
    limitations_quality: float = Field(ge=0.0, le=1.0, description="Overall score between 0.0 and 1.0.")
    summary: str = Field(default='null', description="One or two sentences on the most important issue, if any.")
    
    overall_score: Optional[float] = Field(default=None, ge=0.0, le=1.0, description="Overall score between 0.0 and 1.0.")
    
    @model_validator(mode='after')
    def compute_overall_score(cls, values):
        # Compute the overall score as the average of all dimension scores
        dimension_scores = [
            values.get('factual_grounding'),
            values.get('material_completeness'),
            values.get('concision_and_readability'),
            values.get('existing_summary_handling'),
            values.get('confidence_calibration'),
            values.get('importance_calibration'),
            values.get('title_fidelity'),
            values.get('limitations_quality')
        ]
        
        # Filter out None values in case any dimension score is missing
        valid_scores = [score for score in dimension_scores if score is not None]
        
        if valid_scores:
            overall_score = sum(valid_scores) / len(valid_scores)
        else:
            overall_score = None
        
        values['overall_score'] = overall_score
        return values