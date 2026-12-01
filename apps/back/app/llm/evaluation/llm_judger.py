from typing import TypeVar, Callable
from langchain_ollama import ChatOllama
from langchain.messages import SystemMessage, HumanMessage
from pydantic import BaseModel
from langfuse import get_client

from ..invoke import invoke_with_retries
from ..prompts import get_prompt

T = TypeVar("T", bound=BaseModel)

def score_agent_output(
    input: str,
    output: str,
    trace_id: str,
    judger_name: str,
    output_schema: Callable[..., T],
    model_name: str,
    model_source: str,
    prompt_version: str,
    max_retries: int,
    api_key: str,
    logger=None
):
    
    
    if model_source == 'ollama':
        llm_client = ChatOllama(model=model_name, api_key=api_key)
    else:
        raise ValueError(f"Unsupported model source: {model_source}")
    
    llm_client = llm_client.with_structured_output(output_schema, include_raw=True)
    
    prompt = get_prompt(judger_name, version=prompt_version)
    
    content = f"""
    agent_input: {input}
    agent_output: {output}
    """
    
    result =  invoke_with_retries(
        llm_client=llm_client,
        messages=[SystemMessage(content=prompt), HumanMessage(content=content)],
        parse_fn= output_schema.model_validate_json,
        max_retries=max_retries,
        callback_handler=None,
        logger=logger
    )
    
    for attr in result.__dataclass_fields__:
        value = getattr(result, attr)
        if isinstance(value, float):
            if not (0.0 <= value <= 1.0):
                raise ValueError(f"Attribute '{attr}' has value {value}, which is out of the expected range [0.0, 1.0].")
    
    get_client().update_current_span(metadata={"judger_name": judger_name, "trace_id": trace_id})