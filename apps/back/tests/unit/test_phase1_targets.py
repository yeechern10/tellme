"""Phase 1 target behaviour that needs no DB: tokenizer decode, summary batching, response building, config,
entities and Brave result parsing. Written failing before the fixes (see the rebuild plan, Phase 1)."""

import json
from datetime import UTC, datetime
from uuid import uuid4

import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.domain import Article, Event, Keyword
from app.llm.summary import get_contents
from app.llm.tokenizer import TokenizerWrapper
from app.packages.collect_news import brave_search_result_interpretation
from tests.pipeline.fakes import FakeTokenizer

pytestmark = pytest.mark.target

SUMMARY_ARTICLE_KEYS = {"article_title", "article_source", "article_published_at", "article_content",
                        "content_truncated"}


class _Underlying:
    def __init__(self):
        self.decoded = []

    def decode(self, ids, **kwargs):
        self.decoded.append((list(ids), kwargs))
        return "text"


@pytest.mark.parametrize("source", ["deepseek", "ollama", "openai"])
def test_tokenizer_wrapper_decodes(source):
    wrapper = TokenizerWrapper.__new__(TokenizerWrapper)
    wrapper.model_name, wrapper.model_source, wrapper.logger = "m", source, None
    wrapper.tokenizer = _Underlying()

    assert wrapper.decode([1, 2, 3]) == "text"
    assert wrapper.tokenizer.decoded[0][0] == [1, 2, 3]


def _article(title, content, day=10, snippet=None):
    return Article(id=uuid4(), title=title, link=f"https://t.test/{title}", content=content, snippet=snippet,
                   source="t.test", published_at=datetime(2026, 12, day, tzinfo=UTC))


def test_get_contents_returns_prompt_shaped_articles_and_splits_long_content():
    short = _article("short", "few words here", day=10)
    long = _article("long", " ".join(f"w{i}" for i in range(300)), day=11)
    tokenizer = FakeTokenizer()
    budget = len(tokenizer.encode("system prompt")) + 120

    batches = get_contents(article_ids={short.id, long.id}, articles_dict={a.id: a for a in (short, long)},
                           model_name="deepseek-flash", model_source="deepseek", sys_prompt="system prompt",
                           max_output_tokens=10, tokenizer=tokenizer, max_input_tokens=budget)

    items = [item for batch in batches for item in batch]
    assert all(set(item) == SUMMARY_ARTICLE_KEYS for item in items)
    assert items[0]["article_title"] == "short" and items[0]["content_truncated"] is False  # oldest first
    long_chunks = [i for i in items if i["article_title"] == "long"]
    assert len(long_chunks) > 1 and all(i["content_truncated"] for i in long_chunks)
    assert " ".join(i["article_content"] for i in long_chunks) == long.content  # nothing lost or repeated
    for batch in batches:
        assert sum(len(tokenizer.encode(json.dumps(i))) for i in batch) <= 120


def test_get_contents_uses_snippet_and_skips_articles_without_text():
    snippet_only = _article("snippet", None, snippet="just a snippet")
    empty = _article("empty", None)
    batches = get_contents(article_ids={snippet_only.id, empty.id},
                           articles_dict={snippet_only.id: snippet_only, empty.id: empty},
                           model_name="deepseek-flash", model_source="deepseek", sys_prompt="p",
                           max_output_tokens=10, tokenizer=FakeTokenizer())
    assert [[i["article_title"] for i in b] for b in batches] == [["snippet"]]
    assert batches[0][0]["content_truncated"] is True
    assert get_contents(article_ids={empty.id}, articles_dict={empty.id: empty}, model_name="deepseek-flash",
                        model_source="deepseek", sys_prompt="p", max_output_tokens=10,
                        tokenizer=FakeTokenizer()) == []


def _keyword(label, path_str):
    return Keyword(id=uuid4(), label=label, path_str=path_str)


def test_event_response_sorts_keywords_by_relevance_and_tolerates_missing_values():
    from app.api.v1.events import build_event_response

    start = datetime(2026, 12, 10, tzinfo=UTC)
    low, high, no_path = _keyword("Low", "Root > Low"), _keyword("High", "Root > High"), _keyword("Loose", None)
    article = Article(id=uuid4(), title="t", link="https://t.test/a")  # no snippet, date or source
    event = Event(id=uuid4(), title="E", summary="S", importance_score=0.5, published_at_range_start=start,
                  published_at_range_end=start,
                  keywords={low.id: (low, 0.2), high.id: (high, 0.9), no_path.id: (no_path, 0.5)},
                  articles={article.id: article})

    body = build_event_response([event]).model_dump(mode="json")

    shown = body["events"][0]
    assert [k["label"] for k in shown["keywords"]] == ["High", "Loose", "Low"]
    assert shown["keywords"][1]["path"] == ["Loose"]
    assert shown["articles"] == [{"title": "t", "link": "https://t.test/a", "snippet": None,
                                  "published_at": None, "source": None}]
    assert shown["published_at_range"] == ["2026-12-10T00:00:00Z", "2026-12-10T00:00:00Z"]


def _settings(**kwargs):
    return Settings(_env_file=None, DEEPSEEK_API_KEY="k", AGENT_SOURCE="deepseek", AGENT_MODEL="m",
                    JUDGER_SOURCE="ollama", JUDGER_MODEL="j", **kwargs)


def test_unimplemented_search_api_is_rejected():
    with pytest.raises(ValidationError, match="SEARCH_API"):
        _settings(SEARCH_API="serper", SERPER_API_KEY="k")


def test_missing_required_keys_are_named():
    assert _settings(BRAVE_SEARCH_API_KEY="k").missing_required_keys() == []
    assert _settings().missing_required_keys() == ["BRAVE_SEARCH_API_KEY"]
    s = Settings(_env_file=None, BRAVE_SEARCH_API_KEY="k", AGENT_SOURCE="deepseek", AGENT_MODEL="m",
                 JUDGER_SOURCE="ollama", JUDGER_MODEL="j")
    assert s.missing_required_keys() == ["DEEPSEEK_API_KEY"]


def test_keyword_entity_matches_the_db_row():
    row = {"id": uuid4(), "label": "Floods", "keyword_type": "iptc_media_topic", "synonyms": None,
           "path": "a.b", "embedding": None}
    keyword = Keyword(**row)
    assert keyword.keyword_type == "iptc_media_topic"
    assert keyword.synonyms == []


def test_brave_page_age_is_preferred_over_relative_age():
    response = {"type": "news", "results": [
        {"title": "A", "url": "https://t.test/a", "age": "2 hours ago", "page_age": "2026-12-10T06:30:00",
         "meta_url": {"hostname": "t.test"}},
        {"title": "B", "url": "https://t.test/b", "age": "3 hours ago", "meta_url": {"hostname": "t.test"}},
    ]}
    a, b = brave_search_result_interpretation(response)
    assert a.published_at == datetime(2026, 12, 10, 6, 30, tzinfo=UTC)
    assert b.published_at is not None  # falls back to the relative age
