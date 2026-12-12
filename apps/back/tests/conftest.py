import os

# Tests must never send traces to a real Langfuse project, whatever apps/back/.env says.
os.environ["LANGFUSE_TRACING_ENABLED"] = "false"
os.environ.setdefault("LANGFUSE_PUBLIC_KEY", "pk-test")
os.environ.setdefault("LANGFUSE_SECRET_KEY", "sk-test")
os.environ.setdefault("LANGFUSE_HOST", "http://localhost:1")

pytest_plugins = ["tests.db_fixtures"]


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _no_llm_backoff(monkeypatch):
    """Retry backoff is real time; tests that exercise retries should not wait."""
    from app.llm import invoke

    monkeypatch.setattr(invoke, "BACKOFF_BASE_SECONDS", 0.0)
