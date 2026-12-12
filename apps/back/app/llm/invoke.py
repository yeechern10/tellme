from langfuse import observe, get_client
from langfuse.langchain.CallbackHandler import LangchainCallbackHandler
from langchain_core.messages import SystemMessage, HumanMessage
from pydantic import BaseModel
import random
import time
from typing import Callable, Optional, TypeVar

from ..packages import raw_message_json


T = TypeVar("T", bound=BaseModel)

BACKOFF_BASE_SECONDS = 1.0  # tests set this to 0
BACKOFF_MAX_SECONDS = 30.0


def _status_code(error: Exception) -> Optional[int]:
    status = getattr(error, "status_code", None)
    if status is None:
        status = getattr(getattr(error, "response", None), "status_code", None)
    return status if isinstance(status, int) else None


def is_retryable(error: Exception) -> bool:
    """4xx client errors (bad key, bad request, unknown model) fail the same way every time; 408 and 429 do not."""
    status = _status_code(error)
    return not (status is not None and 400 <= status < 500 and status not in (408, 429))


def backoff_seconds(attempt: int) -> float:
    """Full jitter: a random wait up to base * 2^(attempt-1), capped."""
    return random.uniform(0, min(BACKOFF_MAX_SECONDS, BACKOFF_BASE_SECONDS * 2 ** (attempt - 1)))

def _single_attempt(attempt, llm_client, messages, parse_fn, callback_handler,logger=None):
    get_client().update_current_span(metadata={"attempt": attempt})
    if callback_handler:
        response = llm_client.invoke(messages,config={"callbacks": [callback_handler]})
    else:
        response = llm_client.invoke(messages)
    raw_message = response.get("raw")
    raw_ai_message = raw_message_json(raw_message)
    parsed = response.get("parsed")
    parsing_error = response.get("parsing_error")
    
    if logger:
        logger.debug(f"{get_client().get_current_trace_id()}: response for attempt {attempt}: {raw_ai_message}")
        
    if parsing_error or not parsed:
        if not raw_ai_message.strip():
            metadata = getattr(raw_message, "response_metadata", {}) or {}
            tool_calls = getattr(raw_message, "tool_calls", None) or []
            tool_names = [call.get("name") for call in tool_calls if isinstance(call, dict)]
            finish_reason = metadata.get("finish_reason", "unknown")
            raise ValueError(
                "Model returned empty structured-output content "
                f"(finish_reason={finish_reason}, tool_calls={tool_names}, "
                f"parsing_error={parsing_error})"
            )
        if logger:
            logger.warning(f"Auto parsing error for attempt {attempt}: {parsing_error}. Raw AI message: {raw_ai_message}. Trying manual parsing.")
            
        return parse_fn(raw_ai_message)
    
    return parsed

@observe()
def invoke_with_retries(
    llm_client,
    messages: list[SystemMessage | HumanMessage],
    parse_fn: Callable[..., T],
    max_retries: int,
    callback_handler: Optional[LangchainCallbackHandler] = None,
    logger=None) -> tuple[T, int]:
    for attempt in range(1, max_retries + 1):
        try:
            result = _single_attempt(attempt, llm_client, messages, parse_fn, callback_handler, logger)
            get_client().update_current_span(metadata={"final_status": "success", "total_attempts": attempt})
            
            return result, attempt
        except Exception as e:
            if logger:
                logger.warning(f"LLM invoke failed: {e}, attempt {attempt}/{max_retries}")
            if not is_retryable(e):
                get_client().update_current_span(metadata={"final_status": "failed", "total_attempts": attempt})
                raise
            if attempt < max_retries:
                time.sleep(backoff_seconds(attempt))
    
    get_client().update_current_span(metadata={"final_status": "failed", "total_attempts": max_retries})
        
    if logger:
        logger.error(f"Failed to get a valid response from the LLM after {max_retries} attempts.")
    raise Exception(f"Failed to get a valid response from the LLM after {max_retries} attempts.")

