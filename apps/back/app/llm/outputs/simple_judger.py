from pydantic import BaseModel, Field

class SimpleJudgerResult(BaseModel):
    overall_score: float = Field(ge=0.0, le=1.0, description="Overall score between 0.0 and 1.0.")
