from pydantic import BaseModel, Field, field_validator

MAX_ITEMS = 10


class ChatInterestResult(BaseModel):
    """What a chat message shows the user cares about."""

    companies: list[str] = Field(default_factory=list, description="Company names the user asks or talks about")
    locations: list[str] = Field(default_factory=list, description="ISO 3166 codes: country (MY) or subdivision (US-CA)")
    topics: list[str] = Field(default_factory=list, description="News subjects, a few words each")

    @field_validator("companies", "locations", "topics", mode="after")
    @classmethod
    def _cap(cls, items: list[str]) -> list[str]:
        return [i.strip() for i in items if i and i.strip()][:MAX_ITEMS]
