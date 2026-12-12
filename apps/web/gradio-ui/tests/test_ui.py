"""The UI's client and formatting, against a fake API (httpx MockTransport); no backend needed."""

import json

import gradio as gr
import httpx
import pytest

from gradio_ui import build_ui, views
from gradio_ui.client import ApiError, TellMeClient

EVENT = {
    "id": "0193-e1", "title": "Rate cut", "summary": "The bank cut rates.", "importance_score": 0.8123,
    "published_at_range": ["2026-12-09T08:00:00Z", "2026-12-10T09:30:00Z"],
    "keywords": [{"label": "interest rates", "path": ["economy", "interest rates"]},
                 {"label": "a", "path": ["a"]}, {"label": "b", "path": ["b"]}, {"label": "c", "path": ["c"]}],
    "articles": [{"title": "Bank [cuts] rates", "link": "https://a.test/1", "snippet": None,
                  "published_at": "2026-12-09T08:00:00Z", "source": "a.test"},
                 {"title": "No meta", "link": "https://b.test/2", "snippet": None, "published_at": None,
                  "source": None}],
}
KEYWORDS = [{"source_id": "medtop:04", "label": "economy", "parent_source_id": None, "depth": 1,
             "path": ["economy"], "event_count": 2},
            {"source_id": "medtop:0401", "label": "interest rates", "parent_source_id": "medtop:04", "depth": 2,
             "path": ["economy", "interest rates"], "event_count": 1}]
LOCATIONS = [{"code": "US", "name": "United States", "kind": "country", "country_code": "US", "parent_code": None,
              "subdivision_type": None, "event_count": 3},
             {"code": "US-CA", "name": "California", "kind": "subdivision", "country_code": "US",
              "parent_code": "US", "subdivision_type": "State", "event_count": 1}]
COMPANIES = [{"id": "c1", "name": "Nvidia", "aliases": [], "ticker": "NVDA", "event_count": 2}]
STORED = {**EVENT, "locations": [{"code": "US-CA", "name": "California", "kind": "subdivision"}],
          "companies": [{"id": "c1", "name": "Nvidia"}]}


@pytest.fixture
def api():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        path = request.url.path
        if path == "/v1/events":
            return httpx.Response(200, json={"events": [EVENT]})
        if path == "/v1/events/missing":
            return httpx.Response(404, json={"detail": "event not found"})
        if path.startswith("/v1/events/"):
            return httpx.Response(200, json=EVENT)
        if path == "/v1/keywords":
            return httpx.Response(200, json=KEYWORDS)
        if path == "/v1/locations":
            return httpx.Response(200, json=LOCATIONS)
        if path == "/v1/companies":
            return httpx.Response(200, json=COMPANIES)
        if path == "/v1/jobs":
            return httpx.Response(202, json={"job_id": "j1", "status": "queued"})
        if path == "/v1/jobs/j1":
            return httpx.Response(200, json={"job_id": "j1", "status": "succeeded", "request": {},
                                             "created_at": "2026-12-10T09:00:00Z", "started_at": None,
                                             "finished_at": "2026-12-10T09:02:00Z", "error": None,
                                             "failed_events": [], "result": {"events": [EVENT]}})
        return httpx.Response(500, text="boom")

    return TellMeClient("http://api.test/", transport=httpx.MockTransport(handler)), calls


def test_client_sends_only_set_filters_and_reads_responses(api):
    client, calls = api
    assert client.list_events(limit=5, keyword="medtop:04", min_importance=None) == [EVENT]
    assert dict(calls[-1].url.params) == {"limit": "5", "offset": "0", "keyword": "medtop:04"}
    assert client.get_event("e1")["title"] == "Rate cut"
    assert client.list_keywords()[1]["depth"] == 2 and calls[-1].url.params["used"] == "true"
    assert client.submit_job(["q"], "pd", "en") == {"job_id": "j1", "status": "queued"}
    assert json.loads(calls[-1].content) == {"query_list": ["q"], "time_range": "pd", "language": "en"}
    assert client.get_job("j1")["status"] == "succeeded"
    client.list_events(location="US", company="Nvidia")
    assert dict(calls[-1].url.params) == {"limit": "20", "offset": "0", "location": "US", "company": "Nvidia"}
    assert client.list_locations() == LOCATIONS and calls[-1].url.params["used"] == "true"
    assert client.list_companies() == COMPANIES and calls[-1].url.params["used"] == "true"


def test_location_and_company_views():
    assert views.location_choices(LOCATIONS) == [("All locations", ""), ("United States (3)", "US"),
                                                 (" California (1)", "US-CA")]
    assert views.company_choices(COMPANIES) == [("All companies", ""), ("Nvidia (2)", "Nvidia")]
    md = views.event_markdown(STORED)
    assert "**Locations** California (US-CA)" in md and "**Companies** Nvidia" in md
    assert "**Locations**" not in views.event_markdown(EVENT)  # build results have no entities


def test_client_errors_carry_the_api_detail(api):
    client, _ = api
    with pytest.raises(ApiError, match="404.*event not found"):
        client.get_event("missing")
    with pytest.raises(ApiError, match="500"):
        client.get_job("other")
    unreachable = TellMeClient("http://127.0.0.1:9", timeout=0.5)
    with pytest.raises(ApiError, match="Cannot reach"):
        unreachable.list_keywords()


def test_views():
    assert views.keyword_choices(KEYWORDS) == [("All keywords", ""), ("economy (2)", "medtop:04"),
                                               ("\u2003interest rates (1)", "medtop:0401")]
    assert views.date_bound("2026-12-09", end_of_day=False) == "2026-12-09T00:00:00Z"
    assert views.date_bound("2026-12-09 00:00:00", end_of_day=True) == "2026-12-09T23:59:59Z"
    assert views.date_bound("", end_of_day=True) is None
    with pytest.raises(ValueError):
        views.date_bound("not-a-date", end_of_day=False)
    assert views.event_rows([EVENT]) == [["2026-12-10 09:30", 0.81, "Rate cut", 2,
                                          "interest rates, a, b +1"]]
    md = views.event_markdown(EVENT)
    assert "economy › interest rates" in md
    assert "**Published** 2026-12-09 08:00 UTC – 2026-12-10 09:30 UTC" in md
    same = {**EVENT, "published_at_range": ["2026-12-09T08:00:00Z"] * 2}
    assert "**Published** 2026-12-09 08:00 UTC\n" in views.event_markdown(same)
    assert "- [Bank \\[cuts\\] rates](https://a.test/1) — a.test · 2026-12-09 08:00 UTC" in md
    assert "- [No meta](https://b.test/2)\n" in md + "\n"
    assert views.parse_queries(" a \n\nb\na\n") == ["a", "b"]


def test_job_views():
    job = {"job_id": "j1", "status": "failed", "created_at": "2026-12-10T09:00:00Z", "error": "boom",
           "failed_events": [{"title": "x"}], "result": None}
    md = views.job_markdown(job)
    assert "failed" in md and "boom" in md and "1 event(s) left out" in md
    assert md.splitlines()[1] == "" and md.splitlines()[2].startswith("submitted")  # own paragraph
    assert views.job_results_markdown(job) == ""
    ok = {**job, "status": "succeeded", "error": None, "failed_events": [], "result": {"events": [EVENT]}}
    assert "1 event(s) built" in views.job_markdown(ok)
    assert views.job_results_markdown(ok).startswith("## Rate cut")


def test_build_ui_constructs(api):
    assert isinstance(build_ui(api[0]), gr.Blocks)
