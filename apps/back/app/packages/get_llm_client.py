"""Chat model clients. Clients are cached by their settings, so a build reuses one client (and its HTTP
connection pool) per model instead of building one per call. The app owns retries (`llm/invoke.py`), so the
SDKs' own retries are off."""

from functools import lru_cache
from typing import Optional

from langchain_deepseek import ChatDeepSeek
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

DEFAULT_TIMEOUT = 120.0
DEFAULT_NUM_CTX = 16384


def get_llm_client(
    model_source: str,
    model_name: str,
    api_key: str,
    max_output_tokens: Optional[int] = None,
    num_ctx: int = DEFAULT_NUM_CTX,
    temperature: float = 0.2,
    reasoning: bool = False,
    timeout: float = DEFAULT_TIMEOUT,
    logger=None):
    """A cached chat model client. Raises ValueError for an unsupported source."""
    try:
        return _client(model_source, model_name, api_key, max_output_tokens, num_ctx, temperature, reasoning, timeout)
    except ValueError:
        if logger:
            logger.error(f"Unsupported model source: {model_source}")
        raise


@lru_cache(maxsize=32)
def _client(model_source: str, model_name: str, api_key: str, max_output_tokens: Optional[int], num_ctx: int,
            temperature: float, reasoning: bool, timeout: float):
    if model_source == "ollama":
        # num_ctx is the whole context window: Ollama silently drops input beyond it.
        return ChatOllama(
            model=model_name,
            num_ctx=num_ctx,
            reasoning=reasoning,
            num_predict=max_output_tokens,
            temperature=temperature,
            client_kwargs={"timeout": timeout},
        )

    reasoning_config = {"effort": None, "summary": "auto"} if reasoning else None
    if model_source == "deepseek":
        # DeepSeek Flash defaults to thinking mode; disable it for extraction calls (reasoning=False).
        extra = {} if reasoning else {"extra_body": {"thinking": {"type": "disabled"}}}
        return ChatDeepSeek(model=model_name, api_key=api_key, reasoning=reasoning_config,
                            max_tokens=max_output_tokens, temperature=temperature, timeout=timeout, max_retries=0,
                            **extra)
    if model_source == "openai":
        return ChatOpenAI(model=model_name, api_key=api_key, reasoning=reasoning_config,
                          max_tokens=max_output_tokens, temperature=temperature, timeout=timeout, max_retries=0)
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
