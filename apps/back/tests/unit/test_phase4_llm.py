"""Phase 4: LLM clients are cached and time-limited, retries back off and skip 4xx, Ollama budgets fit num_ctx."""

import pytest
from langchain_core.messages import HumanMessage

from app.llm import invoke
from app.llm.tokenizer import get_model_context_window_size
from app.packages.get_llm_client import get_llm_client


class HTTPError(Exception):
    def __init__(self, status_code):
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


class Flaky:
    """A structured-output client stand-in that raises the given errors, then answers."""

    def __init__(self, *errors):
        self.errors, self.calls = list(errors), 0

    def invoke(self, messages, config=None):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return {"raw": None, "parsed": {"ok": True}, "parsing_error": None}


@pytest.fixture(autouse=True)
def no_wait(monkeypatch):
    waits = []
    monkeypatch.setattr(invoke.time, "sleep", waits.append)
    return waits


def test_clients_are_cached_by_settings_and_have_timeouts_without_sdk_retries():
    a = get_llm_client("deepseek", "deepseek-flash", "k", temperature=0.2, timeout=30)
    assert a is get_llm_client("deepseek", "deepseek-flash", "k", temperature=0.2, timeout=30)
    assert a is not get_llm_client("deepseek", "deepseek-flash", "k", temperature=0.5, timeout=30)
    assert a.request_timeout == 30 and a.max_retries == 0
    ollama = get_llm_client("ollama", "gemma4:e4b", "", num_ctx=8192, timeout=30)
    assert ollama.num_ctx == 8192 and ollama.client_kwargs == {"timeout": 30}


def test_retries_transient_errors_with_backoff(no_wait):
    client = Flaky(HTTPError(429), HTTPError(503), TimeoutError("slow"))
    result, attempts = invoke.invoke_with_retries.__wrapped__(client, [HumanMessage("x")], parse_fn=None,
                                                               max_retries=4)
    assert attempts == 4 and len(no_wait) == 3


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
def test_client_errors_are_not_retried(status, no_wait):
    client = Flaky(HTTPError(status))
    with pytest.raises(HTTPError):
        invoke.invoke_with_retries.__wrapped__(client, [HumanMessage("x")], parse_fn=None, max_retries=3)
    assert client.calls == 1 and no_wait == []


def test_backoff_is_jittered_and_capped():
    assert all(0 <= invoke.backoff_seconds(n) <= invoke.BACKOFF_MAX_SECONDS for n in range(1, 20))


def test_ollama_input_budget_fits_num_ctx():
    assert get_model_context_window_size("gemma4:e4b", "ollama", num_ctx=16384) == 16384
    assert get_model_context_window_size("deepseek-flash", "deepseek", num_ctx=16384) == 1_000_000


def test_embedding_batches_group_by_length_within_the_budget():
    from app.llm.embedding import embed_texts, length_batches

    texts = ["a" * 30_000, "b" * 30, "c" * 3_000, "d" * 30, "e" * 24_000]
    batches = length_batches(texts, budget_tokens=8192)
    assert sorted(i for b in batches for i in b) == [0, 1, 2, 3, 4]
    assert [0] in batches and [4] in batches  # long texts alone
    assert any({1, 3} <= set(b) for b in batches)  # short texts together
    for batch in batches:
        assert max(len(texts[i]) // 3 + 1 for i in batch) * len(batch) <= 8192 or len(batch) == 1

    class Model:  # a vector that names its text, to check the order survives batching
        def embed_documents(self, batch):
            return [[float(len(t))] for t in batch]

    assert embed_texts(texts, Model()) == [[float(len(t))] for t in texts]
