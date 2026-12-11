"""Fixtures shared by the pipeline tests: settings, a tiny keyword tree, and the faked external seams."""

import pytest

from app.core.config import Settings
from tests.pipeline.fakes import FakeLangfuse, FakeLLM, FakeWeb, topic_vector


@pytest.fixture
def settings() -> Settings:
    return Settings(
        _env_file=None,
        BRAVE_SEARCH_API_KEY="test", DEEPSEEK_API_KEY="test",
        AGENT_SOURCE="deepseek", AGENT_MODEL="deepseek-flash",
        JUDGER_SOURCE="ollama", JUDGER_MODEL="gemma4:e4b",
        AGENT_MAX_RETRIES=2, JUDGER_MAX_RETRIES=2,
    )


@pytest.fixture
def keywords(app_db) -> dict[str, str]:
    """A tiny IPTC-like tree: Disaster > Floods, plus Elections. Returns label -> id."""
    with app_db.connect(autocommit=True) as conn:
        def add(label, parent=None, vec_text=""):
            row = conn.execute(
                "INSERT INTO keywords (source_id, label, definition, parent_id, synonyms, keyword_type, embedding) "
                "VALUES (%s, %s, %s, %s, %s, 'iptc_media_topic', %s::vector) RETURNING id",
                (f"src-{label}", label, f"{label} definition", parent, None if label == "Elections" else [],
                 str(topic_vector(vec_text))),  # a NULL synonyms array must work too
            ).fetchone()
            return row[0]

        disaster = add("Disaster")
        return {
            "Disaster": str(disaster),
            "Floods": str(add("Floods", disaster, "flood")),
            "Elections": str(add("Elections", None, "election")),
        }


@pytest.fixture
def fakes(monkeypatch):
    web, llm = FakeWeb(), FakeLLM()
    monkeypatch.setattr("app.packages.collect_news.brave_search_articles", web.search)
    monkeypatch.setattr("app.packages.collect_news.fetch_article_content", web.fetch)
    monkeypatch.setattr("app.llm.detect_event.get_llm_client", llm.client)
    monkeypatch.setattr("app.llm.match_keyword.get_llm_client", llm.client)
    return web, llm


@pytest.fixture
def langfuse(monkeypatch) -> FakeLangfuse:
    recorder = FakeLangfuse()
    monkeypatch.setattr("app.llm.detect_event.get_client", recorder)
    monkeypatch.setattr("app.llm.match_keyword.get_client", recorder)
    return recorder
