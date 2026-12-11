"""Token counting for the summary step's context budget (the summary agent's model tokenizer)."""

import threading
from logging import Logger
from typing import Optional

import tiktoken
from transformers import AutoTokenizer


def get_model_context_window_size(model_name: str, model_source: str, logger: Logger = None,
                                  num_ctx: Optional[int] = None) -> int:
    """The model's context window. For ollama, at most `num_ctx` (the window the client asks Ollama for)."""
    context_size = None
    if model_source == "ollama":
        # Define context window sizes for known Ollama models
        ollama_context_sizes = {
            "gemma4:e4b": 128*1000,
            "gemma3:4b": 128*1000,
        }
        context_size = ollama_context_sizes.get(model_name)
    if model_source == "deepseek":
        # Define context window sizes for known DeepSeek models
        deepseek_context_sizes = {
            "deepseek-flash": 1000*1000,
        }
        context_size = deepseek_context_sizes.get(model_name)
        
    if context_size is None:
        if logger:
            logger.warning(f"Unknown {model_source} model '{model_name}'. Defaulting context window size to 100K tokens.")
        context_size = 100*1000  # Default to 100K tokens for unknown models

    if model_source == "ollama" and num_ctx:
        context_size = min(context_size, num_ctx)
    return context_size

def model_to_hfmodel(model_name: str, logger: Logger = None) -> str:
    # Mapping of model names to Hugging Face model identifiers
    model_mapping = {
        "gemma4:e4b": "google/gemma-4-E4B-it",
        "gemma3:4b": "google/gemma-3-4b-it",
        "maternion/minicpm5:2b": "maternion/minicpm5:2b",
        "deepseek-flash": "deepseek-ai/DeepSeek-V4.1-Flash-1017"
    }
    hf_model = model_mapping.get(model_name)
    if hf_model is None:
        if logger:
            logger.error(f"Unknown model name '{model_name}'. Please provide a valid model name.")
        raise ValueError(f"Unknown model name '{model_name}'. Please provide a valid model name.")
    
    return hf_model

class TokenizerWrapper:
    _lock = threading.Lock()  # HF fast tokenizers raise "Already borrowed" under concurrent use

    def __init__(self, model_name: str, model_source: str, logger: Logger = None):
        self.model_name = model_name
        self.model_source = model_source
        self.logger = logger
        self.tokenizer = self._initialize_tokenizer()

    def _initialize_tokenizer(self) -> AutoTokenizer | tiktoken.Encoding | None:
        if self.model_source == "ollama" or self.model_source == "deepseek":
            return AutoTokenizer.from_pretrained(model_to_hfmodel(self.model_name, self.logger))
        elif self.model_source == "openai":
            return tiktoken.encoding_for_model(self.model_name)
        else:
            if self.logger:
                self.logger.error(f"Unsupported model source: {self.model_source}")
            return None

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        if not self.tokenizer:
            raise ValueError("Tokenizer is not initialized.")
        
        with self._lock:
            if self.model_source in ["ollama", "deepseek"]:
                return self.tokenizer.encode(text, add_special_tokens=add_special_tokens)
            return list(self.tokenizer.encode(text, disallowed_special=()))

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        if not self.tokenizer:
            raise ValueError("Tokenizer is not initialized.")

        with self._lock:
            if self.model_source in ["ollama", "deepseek"]:
                return self.tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)
            return self.tokenizer.decode(list(ids))
