import math
import re
from typing import TypeVar

from langchain.messages import SystemMessage, HumanMessage
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel
from langfuse import get_client

from ..invoke import invoke_with_retries
from ..prompts import get_prompt
from ...packages import get_llm_client

T = TypeVar("T", bound=BaseModel)

_NUMBER_RE = re.compile(
    r"(?<![\w.])[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?(?![\w.])"
)


def parse_single_score(output: str) -> float:
    """Extract exactly one numeric score and validate that it is in [0, 1]."""
    if not isinstance(output, str):
        raise ValueError(f"Judger output must be text, got {type(output).__name__}.")

    matches = list(_NUMBER_RE.finditer(output))
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one number in judger output; found {len(matches)}."
        )

    match = matches[0]
    score = float(match.group())
    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise ValueError(f"Judger score must be a finite number in [0, 1], got {match.group()}.")

    # Reject malformed numeric text such as "0..5", where a regex could
    # otherwise extract only the leading zero.
    residual = output[:match.start()] + output[match.end():]
    if re.search(r"\d", residual):
        raise ValueError("Judger output contains additional numeric characters.")

    return score


def score_agent_output(
    agent_input: str,
    agent_output: str,
    agent_model_name: str,
    agent_model_source: str,
    agent_prompt_version: str,
    agent_temperature: float,
    trace_id: str,
    observation_id: str,
    judger_name: str,
    judger_model_name: str,
    judger_model_source: str,
    judger_prompt_version: str,
    judger_temperature: float,
    max_retries: int,
    api_key: str,
    score_ref: str = "",
    judger_timeout: float = 120.0,
    judger_num_ctx: int = 16384,
    logger=None,
):
    """Judge one agent call and post its `overall_score` to Langfuse. Runs as a background task; failures are
    logged, never raised. `score_ref` (the agent call's group/event ref) keeps score ids unique per call."""
    llm_client = get_llm_client(
        model_source=judger_model_source,
        model_name=judger_model_name,
        api_key=api_key,
        temperature=judger_temperature,
        reasoning=False,
        timeout=judger_timeout,
        num_ctx=judger_num_ctx,
        logger=logger,
    )

    # Keep the retry helper's include_raw response shape without asking the
    # provider for a schema or tool call.
    llm_client = llm_client | RunnableLambda(
        lambda raw: {"raw": raw, "parsed": None, "parsing_error": None}
    )
    prompt = get_prompt(judger_name, version=judger_prompt_version)
    content = f"""
agent_input:
{agent_input}

agent_output:
{agent_output}
"""

    try:
        score, attempts = invoke_with_retries.__wrapped__(
            llm_client=llm_client,
            messages=[SystemMessage(content=prompt), HumanMessage(content=content)],
            parse_fn=parse_single_score,
            max_retries=max_retries,
            callback_handler=None,
            logger=logger,
        )

        get_client().create_score(
            trace_id=trace_id,
            observation_id=observation_id,
            name="overall_score",
            value=round(score, 2),
            data_type="NUMERIC",
            score_id=f"{trace_id}-{judger_name}{'-' + score_ref if score_ref else ''}.overall_score",
            metadata={
                "judger_name": judger_name,
                "judger_model_name": judger_model_name,
                "judger_model_source": judger_model_source,
                "judger_prompt_version": judger_prompt_version,
                "model_name": agent_model_name,
                "model_source": agent_model_source,
                "prompt_version": agent_prompt_version,
                "temperature": agent_temperature,
                "attempts": attempts,
            },
        )
    except Exception as e:
        if logger:
            logger.error(f"Failed to score agent output for judger {judger_name}: {e}")
