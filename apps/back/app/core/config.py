import os
from pathlib import Path
from typing import Annotated, ClassVar, Literal, Optional
from pydantic import Field, SecretStr, field_validator, ValidationInfo, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
import logging
import re

from .paths import ENV_PATH , PROMPTS_DIR

def _version_key(stem: str) -> tuple[int, int, int, int]:
    """
    Convert a version string into a tuple for sorting.
    
    Args:
        stem (str): The stem of the filename, which is expected to be a version string.

    Returns:
        tuple[ is_semver(int), major(int), minor(int), patch(int)]: A tuple that can be used for sorting version strings.
            - is_semver: 1 if the version string is a valid semantic version, 0 otherwise.
            - major: The major version number.
            - minor: The minor version number.
            - patch: The patch version number.
    """
    m = re.fullmatch(r"v?(\d+)(?:\.(\d+))?(?:\.(\d+))?", stem.strip(), re.IGNORECASE)
    if not m:
        return (0, 0, 0, 0)  # Default to a low version if parsing fails
    major, minor, patch = (int(g) if g is not None else 0 for g in m.groups())
    return (1, major, minor, patch)

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file= ENV_PATH,
        env_file_encoding="utf-8",
        extra="ignore",
    )
    # global settings
    PROJECT_NAME: str = "tellme_backend"
    VERSION: str = "0.1.0"
    DESCRIPTION: str = "Backend API for TellMe application"
    LOG_LEVEL: int = logging.INFO 
    
    # agent and judger settings
    AGENT_MAX_RETRIES: int = 3  # attempts per agent call (parse failures, timeouts, 429/5xx)
    JUDGER_MAX_RETRIES: int = 3
    LLM_TIMEOUT_SECONDS: float = 120  # per request
    OLLAMA_NUM_CTX: int = 16384  # Ollama context window; the summary input budget is capped to it
    EVENT_CONCURRENCY: int = 4  # events summarized and tagged at once; 8 was no faster (B3: DeepSeek slows per call)
    FETCH_CONCURRENCY: int = 8  # article pages fetched at once
    FETCH_PER_HOST: int = 2  # ... and at most this many from one site
    FETCH_TOTAL_TIMEOUT_SECONDS: float = 180  # pages not fetched by then count as failed
    JOB_WORKERS: int = 1  # build jobs (POST /v1/jobs) run at once; more wait as queued
    JOB_RETENTION_DAYS: int = 30  # finished jobs older than this are deleted at startup
    # POST /v1/jobs:subscriptions searches at most this many subscribed companies/locations (EventRequest allows 20)
    SUBSCRIPTION_MAX_QUERIES: Annotated[int, Field(ge=1, le=20)] = 20
    SESSION_TTL_DAYS: Annotated[int, Field(ge=1)] = 30  # fixed at login; activity does not extend it
    # Failed logins / password checks allowed per window, per account and per client IP (in memory, one process)
    LOGIN_MAX_FAILURES_PER_ACCOUNT: Annotated[int, Field(ge=1)] = 10
    LOGIN_MAX_FAILURES_PER_IP: Annotated[int, Field(ge=1)] = 50
    LOGIN_FAILURE_WINDOW_SECONDS: Annotated[float, Field(gt=0)] = 900
    AGENT_TEMPERATURE: float = 0.2  # extraction and classification: little variation wanted
    JUDGER_TEMPERATURE: float = 0.0  # scores should be repeatable
    AGENT_SOURCE: str = "deepseek"
    AGENT_MODEL: str = "deepseek-flash"
    JUDGER_SOURCE: str = "ollama"
    JUDGER_MODEL: str = "gemma4:e4b"
    
    
    
    # agent prompt settings
    CHAT_AGENT_PROMPT_VERSION: str = "latest"
    CHAT_JUDGER_PROMPT_VERSION: str = "latest"
    CHAT_INTEREST_AGENT_PROMPT_VERSION: str = "latest"
    CHAT_INTEREST_JUDGER_PROMPT_VERSION: str = "latest"
    ARTICLE_EVENT_GROUPING_AGENT_PROMPT_VERSION: str = "latest"
    EVENT_RESOLUTION_AGENT_PROMPT_VERSION: str = "latest"
    EVENT_SUMMARY_AGENT_PROMPT_VERSION: str = "latest"
    EVENT_KEYWORD_MATCHING_AGENT_PROMPT_VERSION: str = "latest"
    UNCERTAIN_RESOLUTION_AGENT_PROMPT_VERSION: str = "latest"
    
    ARTICLE_EVENT_GROUPING_JUDGER_PROMPT_VERSION: str = "latest"
    EVENT_RESOLUTION_JUDGER_PROMPT_VERSION: str = "latest"
    EVENT_SUMMARY_JUDGER_PROMPT_VERSION: str = "latest"
    EVENT_KEYWORD_MATCHING_JUDGER_PROMPT_VERSION: str = "latest"
    UNCERTAIN_RESOLUTION_JUDGER_PROMPT_VERSION: str = "latest"

    # ---------- embedding ----------
    EMBEDDING_MODEL: str = "BAAI/bge-m3"
    EMBEDDING_BATCH_SIZE: int = 16

    # ---------- token limits ----------
    MAX_ARTICLE_TOKENS: int = 8000
    UNCERTAIN_ARTICLE_REANALYSIS_CONTENT_TRUNCATE: int = 2000
    EVENT_SUMMARY_MAX_OUTPUT_TOKENS:int = 1000

    # ---------- postgres ----------
    POSTGRES_USER: str = "postgres"
    POSTGRES_PASSWORD: SecretStr = SecretStr("postgres")
    POSTGRES_HOST: str = "localhost"
    POSTGRES_PORT: int = 5432
    POSTGRES_DB: str = "tellme_db"
    DB_POOL_MAX_SIZE: int = 6  # API connection pool: EVENT_CONCURRENCY event chains + 2

    # ---------- search ----------
    SEARCH_API: Literal["brave"] = "brave"  # only Brave is implemented (collect_news.collect_article_pipeline)
    BRAVE_SEARCH_API_KEY: SecretStr | None = None
    SERPER_API_KEY: SecretStr | None = None

    # ---------- llm details ----------
    # chat agent and its interest extraction; unset values fall back to AGENT_* / JUDGER_*
    CHAT_AGENT_SOURCE: Optional[str] = None
    CHAT_AGENT_MODEL: Optional[str] = None
    CHAT_JUDGER_SOURCE: Optional[str] = None
    CHAT_JUDGER_MODEL: Optional[str] = None
    CHAT_INTEREST_AGENT_SOURCE: Optional[str] = None
    CHAT_INTEREST_AGENT_MODEL: Optional[str] = None
    CHAT_INTEREST_JUDGER_SOURCE: Optional[str] = None
    CHAT_INTEREST_JUDGER_MODEL: Optional[str] = None

    ARTICLE_EVENT_GROUPING_AGENT_SOURCE: Optional[str] = None
    ARTICLE_EVENT_GROUPING_AGENT_MODEL: Optional[str] = None

    EVENT_RESOLUTION_AGENT_SOURCE: Optional[str] = None
    EVENT_RESOLUTION_AGENT_MODEL: Optional[str] = None

    EVENT_SUMMARY_AGENT_SOURCE: Optional[str] = None
    EVENT_SUMMARY_AGENT_MODEL: Optional[str] = None
    EVENT_SUMMARY_AGENT_API_KEY: SecretStr | None = None

    EVENT_KEYWORD_MATCHING_AGENT_SOURCE: Optional[str] = None
    EVENT_KEYWORD_MATCHING_AGENT_MODEL: Optional[str] = None

    UNCERTAIN_RESOLUTION_AGENT_SOURCE: Optional[str] = None
    UNCERTAIN_RESOLUTION_AGENT_MODEL: Optional[str] = None

    ARTICLE_EVENT_GROUPING_JUDGER_SOURCE: Optional[str] = None
    ARTICLE_EVENT_GROUPING_JUDGER_MODEL: Optional[str] = None

    EVENT_RESOLUTION_JUDGER_SOURCE: Optional[str] = None
    EVENT_RESOLUTION_JUDGER_MODEL: Optional[str] = None

    EVENT_SUMMARY_JUDGER_SOURCE: Optional[str] = None
    EVENT_SUMMARY_JUDGER_MODEL: Optional[str] = None

    EVENT_KEYWORD_MATCHING_JUDGER_SOURCE: Optional[str] = None
    EVENT_KEYWORD_MATCHING_JUDGER_MODEL: Optional[str] = None

    UNCERTAIN_RESOLUTION_JUDGER_SOURCE: Optional[str] = None
    UNCERTAIN_RESOLUTION_JUDGER_MODEL: Optional[str] = None

    # articles left uncertain by grouping and resolution get a full-text review (one extra call per 8 articles)
    UNCERTAIN_RESOLUTION_ENABLED: bool = True
    
    # ---------- interests, chat, Today, digest ----------
    INTEREST_HALF_LIFE_DAYS: Annotated[float, Field(gt=0)] = 30
    INTEREST_W_CHAT: float = 1.0
    INTEREST_W_FILTER: float = 0.5
    INTEREST_W_VIEW: float = 0.3
    INTEREST_KEYWORD_MIN_SIMILARITY: float = 0.55
    ONBOARDING_MIN_FOLLOWS: Annotated[int, Field(ge=0)] = 3
    CHAT_HISTORY_MESSAGES: Annotated[int, Field(ge=1)] = 20
    CHAT_MAX_TOOL_CALLS: Annotated[int, Field(ge=1)] = 6
    CHAT_BUILDS_PER_USER_PER_DAY: Annotated[int, Field(ge=0)] = 3
    CHAT_BUILD_MAX_QUERIES: Annotated[int, Field(ge=1, le=20)] = 3
    TODAY_MAX_EVENTS: Annotated[int, Field(ge=1, le=100)] = 20
    DIGEST_LEARNED_TOPICS_PER_USER: Annotated[int, Field(ge=0)] = 5
    DIGEST_MAX_QUERIES: Annotated[int, Field(ge=1, le=20)] = 20
    DIGEST_LANGUAGE: str = "en"
    DIGEST_SERVICE_TOKEN: SecretStr | None = None
    SMTP_HOST: Optional[str] = None
    SMTP_PORT: int = 587
    SMTP_USERNAME: Optional[str] = None
    SMTP_PASSWORD: SecretStr | None = None
    SMTP_FROM: Optional[str] = None
    SMTP_STARTTLS: bool = True

    # ---------- api keys ----------
    OPENAI_API_KEY: SecretStr | None = None
    DEEPSEEK_API_KEY: SecretStr | None = None
    
    # ---------- misc ----------
    HF_TOKEN: SecretStr | None = None

    # ---------- Langfuse ----------
    LANGFUSE_SECRET_KEY: SecretStr | None = None
    LANGFUSE_PUBLIC_KEY: SecretStr | None = None
    LANGFUSE_BASE_URL: str = "https://jp.cloud.langfuse.com"
    LANGFUSE_TRACING_ENABLED: bool = True

    @property
    def pg_connection_string(self) -> str:
        pwd = self.POSTGRES_PASSWORD.get_secret_value()
        return (
            f"postgresql://{self.POSTGRES_USER}:{pwd}"
            f"@{self.POSTGRES_HOST}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"
        )


    # if no specific agent api key, fallback to chat agent api key
    @property
    def search_api_key(self) -> SecretStr :
        return {
            "brave": self.BRAVE_SEARCH_API_KEY,
            "serper": self.SERPER_API_KEY,
        }.get(self.SEARCH_API)

    def _get_api_key(self, source: str) -> SecretStr:
        if source == "ollama":
            return SecretStr(os.environ.get("OLLAMA_API_KEY", ""))
        elif source == "openai":
            return self.OPENAI_API_KEY
        elif source == "deepseek":
            return self.DEEPSEEK_API_KEY
        else:
            raise ValueError(f"Unsupported agent source: {source}")
    
    @property
    def chat_agent_api_key(self) -> SecretStr:
        return self._get_api_key(self.CHAT_AGENT_SOURCE)

    @property
    def article_event_grouping_api_key(self) -> SecretStr:
        return self._get_api_key(self.ARTICLE_EVENT_GROUPING_AGENT_SOURCE)

    @property
    def event_resolution_api_key(self) -> SecretStr:
        return self._get_api_key(self.EVENT_RESOLUTION_AGENT_SOURCE)

    @property
    def event_summary_api_key(self) -> SecretStr:
        return self._get_api_key(self.EVENT_SUMMARY_AGENT_SOURCE)

    @property
    def event_keyword_matching_api_key(self) -> SecretStr:
        return self._get_api_key(self.EVENT_KEYWORD_MATCHING_AGENT_SOURCE)
    
    @property
    def article_event_grouping_judger_api_key(self) -> SecretStr:
        return self._get_api_key(self.ARTICLE_EVENT_GROUPING_JUDGER_SOURCE)
    
    @property
    def event_resolution_judger_api_key(self) -> SecretStr:
        return self._get_api_key(self.EVENT_RESOLUTION_JUDGER_SOURCE)
    
    @property
    def event_summary_judger_api_key(self) -> SecretStr:
        return self._get_api_key(self.EVENT_SUMMARY_JUDGER_SOURCE)
    
    @property
    def event_keyword_matching_judger_api_key(self) -> SecretStr:
        return self._get_api_key(self.EVENT_KEYWORD_MATCHING_JUDGER_SOURCE)

    _SOURCE_KEY_FIELDS: ClassVar[dict[str, str | None]] = {
        "ollama": None,  # local; OLLAMA_API_KEY is optional
        "openai": "OPENAI_API_KEY",
        "deepseek": "DEEPSEEK_API_KEY",
    }

    def missing_required_keys(self) -> list[str]:
        """Names of the API-key settings the configured search API and step sources need but are unset."""
        needed = ["BRAVE_SEARCH_API_KEY"]
        for prefix in self.STEP_PREFIXES:
            for role in ("AGENT", "JUDGER"):
                field = self._SOURCE_KEY_FIELDS.get(getattr(self, f"{prefix}_{role}_SOURCE"))
                if field and field not in needed:
                    needed.append(field)
        return [name for name in needed if not (getattr(self, name) and getattr(self, name).get_secret_value())]

    _PROMPT_DIRS: ClassVar[dict[str, str]] = {
    "CHAT_AGENT_PROMPT_VERSION": "chat_agent",
    "CHAT_JUDGER_PROMPT_VERSION": "chat_judger",
    "CHAT_INTEREST_AGENT_PROMPT_VERSION": "chat_interest_agent",
    "CHAT_INTEREST_JUDGER_PROMPT_VERSION": "chat_interest_judger",
    "ARTICLE_EVENT_GROUPING_AGENT_PROMPT_VERSION": "article_event_grouping_agent",
    "EVENT_RESOLUTION_AGENT_PROMPT_VERSION": "event_resolution_agent",
    "EVENT_SUMMARY_AGENT_PROMPT_VERSION": "event_summary_agent",
    "EVENT_KEYWORD_MATCHING_AGENT_PROMPT_VERSION": "event_keyword_matching_agent",
    "ARTICLE_EVENT_GROUPING_JUDGER_PROMPT_VERSION": "article_event_grouping_judger",
    "EVENT_RESOLUTION_JUDGER_PROMPT_VERSION": "event_resolution_judger",
    "EVENT_SUMMARY_JUDGER_PROMPT_VERSION": "event_summary_judger",
    "EVENT_KEYWORD_MATCHING_JUDGER_PROMPT_VERSION": "event_keyword_matching_judger",
    "UNCERTAIN_RESOLUTION_AGENT_PROMPT_VERSION": "uncertain_resolution_agent",
    "UNCERTAIN_RESOLUTION_JUDGER_PROMPT_VERSION": "uncertain_resolution_judger",
    }

    STEP_PREFIXES: ClassVar[tuple[str, ...]] = (
        "ARTICLE_EVENT_GROUPING", "EVENT_RESOLUTION", "UNCERTAIN_RESOLUTION", "EVENT_SUMMARY", "EVENT_KEYWORD_MATCHING",
        "CHAT", "CHAT_INTEREST",
    )
    
    @staticmethod
    def parse_prompt_version(v, prompt_dir: Path) -> str:
        # If the version is "latest", find the latest version in the prompt directory
        if isinstance(v, str) and v.lower() == "latest":
            prompt_files = sorted(
                prompt_dir.glob("*.txt"),
                key=lambda f: _version_key(f.stem),
                reverse=True,
            )
            if not prompt_files:
                raise FileNotFoundError(f"No prompt files found in '{prompt_dir}'.")
            
            return prompt_files[0].stem
            
        # if a specific version is provided, check if it exists
        elif isinstance(v, str):
            prompt_file = prompt_dir / f"{v}.txt"
            if not prompt_file.is_file():
                raise FileNotFoundError(
                    f"Prompt version '{v}' not found at '{prompt_file}'."
                )
            return v
        else:
            raise ValueError(f"Invalid version value: {v}")


    @field_validator(*_PROMPT_DIRS, mode="before")
    @classmethod
    def parse_prompt_version_field(cls, v, info: ValidationInfo):
        prompt_dir = PROMPTS_DIR / cls._PROMPT_DIRS[info.field_name]
        return cls.parse_prompt_version(v, prompt_dir)

    @model_validator(mode="after")
    def _apply_config_fallbacks(self):
        for prefix in self.STEP_PREFIXES:
            for role in ["AGENT", "JUDGER"]:
                s_key, m_key = f"{prefix}_{role}_SOURCE", f"{prefix}_{role}_MODEL"
                if getattr(self, s_key) is None:
                    setattr(self, s_key, getattr(self, f"{role}_SOURCE"))
                if getattr(self, m_key) is None:
                    setattr(self, m_key, getattr(self, f"{role}_MODEL"))
        return self
        
settings = Settings()


