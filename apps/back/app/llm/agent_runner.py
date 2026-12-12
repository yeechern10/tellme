"""The agent call pattern, in one place.

Every pipeline step (grouping, resolution, summary, keyword matching) calls its agent the same way: load the
versioned prompt, build the LLM client with structured output, invoke with retries, record a `total_attempts`
score in Langfuse, and queue the step's judger as a background task. A step only builds its input and reads the
validated output.

Hard constraints kept here: the judger is only queued (never run before the response), and settings are read
per step after the global AGENT_* / JUDGER_* fallbacks (`Settings._apply_config_fallbacks`).
"""

import json
from dataclasses import dataclass
from datetime import date, datetime
from logging import Logger
from typing import Optional

from fastapi import BackgroundTasks
from langchain_core.messages import HumanMessage, SystemMessage
from langfuse import get_client
from pydantic import BaseModel

from ..core.config import Settings
from ..packages import get_langfuse_callback_for_current_span, get_llm_client, get_structured_output_client
from .evaluation.llm_judger import score_agent_output
from .invoke import invoke_with_retries
from .outputs import (
    EventGroupingAgentResult,
    EventKeywordMatchingAgentResult,
    EventResolutionAgentResult,
    EventSummaryAgentResult,
    UncertainResolutionAgentResult,
)
from .prompts import get_prompt


def json_default(o):
    if isinstance(o, (datetime, date)):
        return o.isoformat()
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")


def to_json(obj) -> str:
    """Serialize an agent input. Datetimes become ISO strings."""
    return json.dumps(obj, default=json_default)


@dataclass(frozen=True)
class ModelConfig:
    source: str
    model: str
    api_key: str
    prompt_version: str
    temperature: float
    max_retries: int
    timeout: float = 120.0
    num_ctx: int = 16384  # used by ollama only


@dataclass(frozen=True)
class AgentStep:
    """One pipeline step's agent and judger. `name` is the settings prefix in lower case; its prompts live in
    `prompts/<name>_agent/` and `prompts/<name>_judger/`."""

    name: str
    schema: type[BaseModel]
    agent: ModelConfig
    judger: Optional[ModelConfig]
    max_output_tokens: Optional[int] = None

    @classmethod
    def from_settings(cls, settings: Settings, name: str, schema: type[BaseModel],
                      max_output_tokens: Optional[int] = None) -> "AgentStep":
        prefix = name.upper()

        def model(role: str, temperature: float, max_retries: int) -> ModelConfig:
            source = getattr(settings, f"{prefix}_{role}_SOURCE")
            key = settings._get_api_key(source)
            return ModelConfig(
                source=source,
                model=getattr(settings, f"{prefix}_{role}_MODEL"),
                api_key=key.get_secret_value() if key else "",
                prompt_version=getattr(settings, f"{prefix}_{role}_PROMPT_VERSION"),
                temperature=temperature,
                max_retries=max_retries,
                timeout=settings.LLM_TIMEOUT_SECONDS,
                num_ctx=settings.OLLAMA_NUM_CTX,
            )

        return cls(
            name=name,
            schema=schema,
            agent=model("AGENT", settings.AGENT_TEMPERATURE, settings.AGENT_MAX_RETRIES),
            judger=model("JUDGER", settings.JUDGER_TEMPERATURE, settings.JUDGER_MAX_RETRIES),
            max_output_tokens=max_output_tokens,
        )

    @property
    def prompt(self) -> str:
        return get_prompt(f"{self.name}_agent", version=self.agent.prompt_version)

    @property
    def metadata(self) -> dict:
        return {"model_name": self.agent.model, "model_source": self.agent.source,
                "prompt_version": self.agent.prompt_version, "temperature": self.agent.temperature}


@dataclass(frozen=True)
class PipelineSteps:
    grouping: AgentStep
    resolution: AgentStep
    summary: AgentStep
    keywords: AgentStep
    uncertain: AgentStep

    @classmethod
    def from_settings(cls, settings: Settings) -> "PipelineSteps":
        return cls(
            grouping=AgentStep.from_settings(settings, "article_event_grouping", EventGroupingAgentResult),
            resolution=AgentStep.from_settings(settings, "event_resolution", EventResolutionAgentResult),
            summary=AgentStep.from_settings(settings, "event_summary", EventSummaryAgentResult,
                                            max_output_tokens=settings.EVENT_SUMMARY_MAX_OUTPUT_TOKENS),
            keywords=AgentStep.from_settings(settings, "event_keyword_matching", EventKeywordMatchingAgentResult),
            uncertain=AgentStep.from_settings(settings, "uncertain_resolution", UncertainResolutionAgentResult),
        )


def run_agent(
    step: AgentStep,
    user_content: str,
    *,
    score_ref: str = "",
    judge: bool = True,
    background_tasks: Optional[BackgroundTasks] = None,
    logger: Optional[Logger] = None,
) -> BaseModel:
    """Call the step's agent on `user_content` and return the validated output.

    `score_ref` (a short ref such as a group or event ref) makes the Langfuse score ids unique when a step runs
    more than once in a trace. Raises when the agent fails after its retries.
    """
    langfuse = get_client()
    llm_client = get_llm_client(
        model_source=step.agent.source,
        model_name=step.agent.model,
        api_key=step.agent.api_key,
        temperature=step.agent.temperature,
        max_output_tokens=step.max_output_tokens,
        reasoning=False,
        timeout=step.agent.timeout,
        num_ctx=step.agent.num_ctx,
        logger=logger,
    )
    llm_client = get_structured_output_client(llm_client, step.agent.source, step.schema)
    langfuse.update_current_span(metadata=step.metadata)

    validated, attempts = invoke_with_retries(
        llm_client,
        [SystemMessage(content=step.prompt), HumanMessage(content=user_content)],
        parse_fn=step.schema.model_validate_json,
        max_retries=step.agent.max_retries,
        callback_handler=get_langfuse_callback_for_current_span(),
        logger=logger,
    )

    trace_id = langfuse.get_current_trace_id()
    observation_id = langfuse.get_current_observation_id()
    suffix = f"-{score_ref}" if score_ref else ""
    langfuse.create_score(
        trace_id=trace_id,
        observation_id=observation_id,
        name="total_attempts",
        value=attempts,
        data_type="NUMERIC",
        score_id=f"{trace_id}-{step.name}_attempts{suffix}",
        metadata={"final_status": "success", "total_attempts": attempts, **step.metadata},
    )

    if judge and background_tasks and step.judger:
        background_tasks.add_task(
            score_agent_output,
            agent_input=user_content,
            agent_output=validated.model_dump_json(),
            agent_model_name=step.agent.model,
            agent_model_source=step.agent.source,
            agent_prompt_version=step.agent.prompt_version,
            agent_temperature=step.agent.temperature,
            trace_id=trace_id,
            observation_id=observation_id,
            judger_name=f"{step.name}_judger",
            score_ref=score_ref,
            judger_model_name=step.judger.model,
            judger_model_source=step.judger.source,
            judger_prompt_version=step.judger.prompt_version,
            judger_temperature=step.judger.temperature,
            max_retries=step.judger.max_retries,
            api_key=step.judger.api_key,
            judger_timeout=step.judger.timeout,
            judger_num_ctx=step.judger.num_ctx,
            logger=logger,
        )
    return validated
