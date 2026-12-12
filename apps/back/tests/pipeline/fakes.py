"""Deterministic stand-ins for the pipeline's external seams: search, fetch, embeddings, tokenizer, LLMs.

The fake LLM answers from the prompt input it is given (the same JSON/text the real model would get), so
the pipeline's own ref mapping and DB writes run for real. Every message sent to a "model" is recorded so
tests can check what LLMs would have seen.
"""

import json
import math
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime

from langchain_core.messages import AIMessage

from app.domain import Article
from app.llm.outputs import (
    ChatInterestResult,
    EventGroupingAgentResult,
    EventKeywordMatchingAgentResult,
    EventResolutionAgentResult,
    EventSummaryAgentResult,
    UncertainResolutionAgentResult,
)

DIM = 1024
TOPICS = ["flood", "election", "opinion"]  # one embedding axis per topic


def topic_of(text: str) -> str | None:
    lowered = text.lower()
    return next((t for t in TOPICS if t in lowered), None)


def topic_vector(text: str) -> list[float]:
    """Unit vector: texts sharing a topic have cosine distance 0, different topics ~1."""
    vec = [0.0] * DIM
    topic = topic_of(text)
    if topic:
        vec[TOPICS.index(topic)] = 1.0
    vec[DIM - 1] = 0.05  # never a zero vector
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec]


class FakeEmbeddings:
    def __init__(self):
        self.calls: list[list[str]] = []

    def embed_documents(self, texts):
        self.calls.append(list(texts))
        return [topic_vector(t) for t in texts]


class FakeTokenizer:
    """Whitespace 'tokens' with a shared vocabulary, so decode(encode(text)) gives the words back."""

    model_name = "deepseek-flash"
    model_source = "deepseek"

    def __init__(self):
        self.vocab: dict[str, int] = {}
        self.words: list[str] = []

    def encode(self, text, add_special_tokens=True):
        ids = []
        for word in text.split():
            if word not in self.vocab:
                self.vocab[word] = len(self.words)
                self.words.append(word)
            ids.append(self.vocab[word])
        return ids

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(self.words[i] for i in ids)


@dataclass
class SearchResult:
    title: str
    link: str
    content: str
    published_at: datetime
    source: str = "example.com"

    def to_article(self) -> Article:
        return Article(
            title=self.title,
            link=self.link,
            snippet=self.content[:80],
            published_at=self.published_at,
            source=self.source,
            article_language="en",
            article_type="news_result",
        )


@dataclass
class FakeWeb:
    """Search returns the configured results (fresh Article objects every call); fetch returns their content."""

    results: list[SearchResult] = field(default_factory=list)
    fetched: list[str] = field(default_factory=list)

    def search(self, brave_search_api_key, queries, time_range="pd", language="en", logger=None, search_limit=None):
        return [r.to_article() for r in self.results]

    def fetch(self, url, scraper, logger=None, try_time=0, error_msg=""):
        self.fetched.append(url)
        for r in self.results:
            if r.link == url:
                # Like fetch_article_content: empty extracted text is a failure.
                return (r.content, True) if r.content else ("failed: Empty content fetched", False)
        return "failed: not found", False


LOC_MARKER = re.compile(r"\bloc:([A-Z]{2}(?:-[A-Z0-9]+)?)")
COMPANY_MARKER = re.compile(r"\bco:(\w+)")


def _titled(topic: str) -> str:
    return f"{topic.capitalize()} event"


def _respond(schema, text: str):
    if schema is EventGroupingAgentResult:
        articles = json.loads(text)
        groups: dict[str, list[str]] = {}
        non_events = []
        for a in articles:
            if a["title"].lower().startswith("opinion"):
                non_events.append({"article_ref": a["article_ref"], "reason": "opinion"})
            else:
                groups.setdefault(topic_of(a["title"]) or "misc", []).append(a["article_ref"])
        return {
            "event_groups": [
                {
                    "group_ref": f"G_{i}",
                    "event_candidate_title": _titled(topic),
                    "article_refs": refs,
                    "grouping_evidence": f"titles mention {topic}",
                    "confidence": 0.9,
                }
                for i, (topic, refs) in enumerate(sorted(groups.items()), start=1)
            ],
            "non_event_articles": non_events,
        }

    if schema is EventResolutionAgentResult:
        payload = json.loads(text)
        refs = [a["article_ref"] for a in payload["articles"]]
        topic = topic_of(payload["articles"][0]["title"]) or "misc"
        if payload["similar_article_events"]:
            target = payload["similar_article_events"][0]
            decision = "match_similar_article_event"
        else:
            target = next((e for e in payload["same_batch_events"] if topic_of(e["event_title"]) == topic), None)
            decision = "match_same_batch"
        if target:
            return {"match_candidate": [{
                "event_ref": target["event_ref"], "decision": decision, "article_refs": refs,
                "confidence": 0.9, "evidence": "same topic",
            }]}
        return {"create_new": [{
            "temporary_event_id": "T_1", "event_title": _titled(topic), "article_refs": refs,
            "confidence": 0.9, "evidence": "new topic",
        }]}

    if schema is UncertainResolutionAgentResult:
        payload = json.loads(text)
        answer = {"match_candidate": [], "create_new": [], "non_event_articles": [], "still_uncertain": []}
        for a in payload["articles"]:
            topic = topic_of(a["title"] + " " + a["text"])
            target = next((e for e in payload["candidate_events"] if topic and topic_of(e["event_title"]) == topic), None)
            if a["title"].lower().startswith("opinion"):
                answer["non_event_articles"].append({"article_ref": a["article_ref"], "reason": "opinion"})
            elif target:
                answer["match_candidate"].append({"event_ref": target["event_ref"], "article_refs": [a["article_ref"]],
                                                  "confidence": 0.8, "evidence": "same topic in the text"})
            elif topic:
                answer["create_new"].append({"event_title": _titled(topic), "article_refs": [a["article_ref"]],
                                             "confidence": 0.8, "evidence": "new topic in the text"})
            else:
                answer["still_uncertain"].append({"article_ref": a["article_ref"], "reason": "no topic"})
        return answer

    if schema is EventSummaryAgentResult:
        payload = json.loads(text)
        topic = topic_of(payload["event"]["event_title"] + " " + text) or "misc"
        n = len(payload["articles"])
        # Places and companies: the event's current ones plus the markers in the article text
        # ("loc:US-CA", "co:Nvidia"), as a model keeping the complete list would.
        content = " ".join(a["article_content"] for a in payload["articles"])
        locations = {(loc["country_code"], loc["subdivision_code"]): loc
                     for loc in payload["event"].get("current_locations") or []}
        for code in LOC_MARKER.findall(content):
            country, _, sub = code.partition("-")
            key = (country, code if sub else None)
            locations.setdefault(key, {"country_code": key[0], "subdivision_code": key[1], "name": code})
        locations = list(locations.values())
        companies = [{"name": c["name"]} for c in payload["event"].get("current_companies") or []]
        for name in COMPANY_MARKER.findall(content):
            if name not in {c["name"] for c in companies}:
                companies.append({"name": name, "aliases": [f"{name} Inc."]})
        return {
            "event_title": _titled(topic),
            "summary": f"{topic.capitalize()} summary from {n} article(s).",
            "confidence_score": 0.8,
            "importance_score": 0.6,
            "locations": locations,
            "companies": companies,
        }

    if schema is EventKeywordMatchingAgentResult:
        payload = json.loads(text)
        topic = topic_of(payload["event"]["event_title"])
        return {"keyword_matches": [
            {"keyword_ref": k["keyword_ref"], "relevance_score": 0.9, "reason": "label matches topic"}
            for k in payload["candidate_keywords"]
            if topic and topic_of(k["label"]) == topic
        ]}

    if schema is ChatInterestResult:  # markers in the message: co:Name, loc:US-CA, topic:some words
        return {"companies": re.findall(r"co:(\w+)", text), "locations": re.findall(r"loc:([A-Z]{2}(?:-\w+)?)", text),
                "topics": [t.strip() for t in re.findall(r"topic:([a-z ]+)", text)]}

    raise AssertionError(f"unexpected schema {schema}")


class FakeLangfuse:
    """Stands in for langfuse.get_client(); records create_score calls."""

    def __init__(self):
        self.scores: list[dict] = []

    def __call__(self):
        return self

    def get_current_trace_id(self):
        return "trace-1"

    def get_current_observation_id(self):
        return "obs-1"

    def update_current_span(self, **_kwargs):
        pass

    def create_score(self, **kwargs):
        self.scores.append(kwargs)


@dataclass
class LLMCall:
    schema: type
    messages: list

    @property
    def text(self) -> str:
        return "\n".join(str(m.content) for m in self.messages)

    @property
    def user_text(self) -> str:
        return str(self.messages[-1].content)


class FakeLLM:
    """Replaces get_llm_client(); records every call made through with_structured_output(...).invoke()."""

    def __init__(self):
        self.calls: list[LLMCall] = []
        # schema -> fn(answer dict) -> answer dict, to make the "model" misbehave (e.g. invent refs).
        self.overrides: dict[type, callable] = {}

    def client(self, **_kwargs):
        return self

    def with_structured_output(self, schema, **_options):
        llm = self

        class _Structured:
            def invoke(self, messages, config=None):
                call = LLMCall(schema, list(messages))
                llm.calls.append(call)
                answer = _respond(schema, call.user_text)
                if schema in llm.overrides:
                    answer = llm.overrides[schema](answer)
                parsed = schema.model_validate(answer)
                return {"raw": AIMessage(content=parsed.model_dump_json()), "parsed": parsed, "parsing_error": None}

        return _Structured()

    def calls_for(self, schema) -> list[LLMCall]:
        return [c for c in self.calls if c.schema is schema]


UUID_RE = re.compile(r"[0-9a-f]{8}[-_][0-9a-f]{4}[-_][0-9a-f]{4}[-_][0-9a-f]{4}[-_][0-9a-f]{12}", re.IGNORECASE)


def at(day: int, hour: int = 8) -> datetime:
    return datetime(2026, 12, day, hour, tzinfo=UTC)
