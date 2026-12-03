from langfuse import observe, Langfuse, get_client
from langfuse.langchain.CallbackHandler import LangchainCallbackHandler
from langchain_core.messages import SystemMessage, HumanMessage
from pydantic import BaseModel
from typing import Callable, Optional, TypeVar

from ..packages import raw_message_json
from .prompts import get_prompt


T = TypeVar("T", bound=BaseModel)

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
    
    get_client().update_current_span(metadata={"final_status": "failed", "total_attempts": max_retries})
        
    if logger:
        logger.error(f"Failed to get a valid response from the LLM after {max_retries} attempts.")
    raise Exception(f"Failed to get a valid response from the LLM after {max_retries} attempts.")

