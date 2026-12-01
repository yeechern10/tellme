from typing import TypeVar, Callable
from langchain_ollama import ChatOllama
from langchain.messages import SystemMessage, HumanMessage
from pydantic import BaseModel
from langfuse import get_client

from ..invoke import invoke_with_retries
from ..prompts import get_prompt

T = TypeVar("T", bound=BaseModel)

def score_agent_output(
    agent_input: str,
    agent_output: str,
    trace_id: str,
    observation_id: str,
    judger_name: str,
    output_schema: type[T],
    model_name: str,
    model_source: str,
    prompt_version: str,
    max_retries: int,
    api_key: str,
    logger=None
):
    
    
    if model_source == 'ollama':
        llm_client = ChatOllama(model=model_name)
    else:
        raise ValueError(f"Unsupported model source: {model_source}")
    
    llm_client = llm_client.with_structured_output(output_schema, include_raw=True)
    
    prompt = get_prompt(judger_name, version=prompt_version)
    
    content = f"""
    agent_input: {agent_input}
    agent_output: {agent_output}
    """
    try:
        result =  invoke_with_retries.__wrapped__(
            llm_client=llm_client,
            messages=[SystemMessage(content=prompt), HumanMessage(content=content)],
            parse_fn= output_schema.model_validate_json,
            max_retries=max_retries,
            callback_handler=None,
            logger=logger
        ).model_dump()
    
        
        for key, value in result.items():
            if value is None or isinstance(value, bool):
                continue  # skip None and bool
            
            if isinstance(value, (float, int)):
                get_client().create_score(
                    trace_id=trace_id,
                    observation_id=observation_id,
                    name=f"{judger_name}.{key}",
                    value= round(value, 2),
                    data_type="NUMERIC",
                    score_id=f"{trace_id}-{judger_name}.{key}",
                    metadata={"model_name": model_name, "model_source": model_source, "prompt_version": prompt_version}
                )
    except Exception as e:
        if logger:
            logger.error(f"Failed to score agent output for judger {judger_name}: {e}")