from typing import Optional

from langchain_ollama import ChatOllama
from langchain_deepseek import ChatDeepSeek
from langchain_openai import ChatOpenAI

def get_llm_client(
    model_source: str,
    model_name: str,
    api_key: str,
    max_output_tokens: Optional[int] = None,
    num_ctx: int = 16384,
    temperature: float = 0.2,
    reasoning: bool = False,
    logger=None):

    if model_source == "ollama":
        # The model was stopping near 4096 tokens and returning truncated JSON.
        return ChatOllama(
            model=model_name,
            num_ctx=num_ctx,
            reasoning=reasoning,
            num_predict=max_output_tokens,
            temperature = temperature
        )
    
    if reasoning:
        reasoning_config = {
        "effort": None,  # Default None; can be "low", "medium", or "high"
        "summary": "auto",  # Can be "auto", "concise", or "detailed"
    }
    else:
        reasoning_config = None
    
    if model_source == "deepseek":
        # DeepSeek Flash defaults to thinking mode. None leaves that default on;
        # explicitly disable it for extraction calls that request reasoning=False.
        deepseek_options = {}
        if not reasoning:
            deepseek_options["extra_body"] = {"thinking": {"type": "disabled"}}
        return ChatDeepSeek(
            model=model_name,
            api_key=api_key,
            reasoning=reasoning_config,
            max_tokens=max_output_tokens,
            temperature=temperature,
            **deepseek_options,
        )
    if model_source == "openai":
        return ChatOpenAI(
            model=model_name,
            api_key=api_key,
            reasoning=reasoning_config,
            max_tokens=max_output_tokens,
            temperature=temperature,
        )

        
    logger.error(f"Unsupported model source: {model_source}")
    raise ValueError(f"Unsupported model source: {model_source}")


def get_structured_output_client(llm_client, model_source: str, schema, include_raw: bool = True):
    """Build a structured-output runnable using the provider-appropriate mode."""
    options = {"include_raw": include_raw}
    if model_source == "deepseek":
        # DeepSeek JSON mode puts the result in assistant content. Its default
        # function-calling mode can leave content empty and put the JSON in
        # tool_calls instead.
        options["method"] = "json_mode"

    return llm_client.with_structured_output(schema, **options)
