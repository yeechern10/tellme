"""Phase 4: article fetching runs in parallel within limits and retries only what can succeed on a retry."""

import threading
import time
from types import SimpleNamespace

import pytest
import requests

from app.packages import collect_news as cn


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    monkeypatch.setattr(cn, "BACKOFF_BASE_SECONDS", 0.0)
    monkeypatch.setattr(cn.trafilatura, "extract", lambda html, **_: html)  # the "page" is its text


class Scraper:
    def __init__(self, *responses):
        self.responses, self.calls = list(responses), 0

    def get(self, url, timeout):
        self.calls += 1
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return SimpleNamespace(status_code=r[0], text=r[1])


def test_transient_failures_are_retried():
    scraper = Scraper(requests.Timeout("slow"), (503, ""), (200, "story"))
    assert cn.fetch_article_content("https://a.test/1", scraper) == ("story", True)
    assert scraper.calls == 3


@pytest.mark.parametrize("response", [(404, ""), (403, "denied"), (200, "   ")])
def test_client_errors_and_empty_pages_fail_at_once(response):
    scraper = Scraper(response, (200, "never asked"))
    text, ok = cn.fetch_article_content("https://a.test/1", scraper)
    assert not ok and scraper.calls == 1


def test_parallel_fetch_respects_total_and_per_host_limits(monkeypatch):
    lock, active, peak = threading.Lock(), {}, {"all": 0}

    def fake_fetch(url, scraper, logger=None):
        host = url.split("/")[2]
        with lock:
            active[host] = active.get(host, 0) + 1
            peak[host] = max(peak.get(host, 0), active[host])
            peak["all"] = max(peak["all"], sum(active.values()))
        time.sleep(0.05)
        with lock:
            active[host] -= 1
        return f"text of {url}", True

    monkeypatch.setattr(cn, "fetch_article_content", fake_fetch)
    urls = [f"https://{host}.test/{i}" for host in ("a", "b", "c") for i in range(6)]
    results = cn.fetch_articles_content(urls, concurrency=4, per_host=2, total_timeout=30)
    assert results == {u: (f"text of {u}", True) for u in urls}
    assert peak["all"] <= 4 and all(peak[f"{h}.test"] <= 2 for h in "abc") and peak["all"] > 1


def test_fetches_past_the_time_cap_count_as_failed(monkeypatch):
    def fake_fetch(url, scraper, logger=None):
        time.sleep(0.5 if url.endswith("slow") else 0)
        return "ok", True

    monkeypatch.setattr(cn, "fetch_article_content", fake_fetch)
    results = cn.fetch_articles_content(["https://a.test/fast", "https://b.test/slow"], total_timeout=0.2)
    assert results["https://a.test/fast"] == ("ok", True)
    assert results["https://b.test/slow"][1] is False and "time cap" in results["https://b.test/slow"][0]
