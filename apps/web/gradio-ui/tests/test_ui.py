"""The UI's client and formatting, against a fake API (httpx MockTransport); no backend needed."""

import json

import gradio as gr
import httpx
import pytest

from gradio_ui import build_ui, views
from gradio_ui.client import ApiError, AuthError, TellMeClient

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


USER = {"id": "u1", "username": "ana", "country_code": "MY", "user_language": "en",
        "created_at": "2026-12-12T00:00:00Z"}
SUBS = {"keywords": [{"source_id": "medtop:0401", "label": "interest rates", "path": ["economy", "interest rates"],
                      "interest_level": None}],
        "locations": [{"code": "US-CA", "name": "California", "kind": "subdivision"}],
        "companies": [{"id": "c1", "name": "Nvidia"}]}
FEED_EVENT = {**STORED, "matched_by": [{"type": "company", "label": "Nvidia"},
                                       {"type": "location", "label": "California"}]}


@pytest.fixture
def auth_api():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        path, method = request.url.path, request.method
        authorized = request.headers.get("authorization") == "Bearer t1"
        if path == "/v1/auth/login":
            body = json.loads(request.content)
            if body["password"] != "password-123":
                return httpx.Response(401, json={"detail": "invalid username or password"})
            return httpx.Response(200, json={"token": "t1", "expires_at": "2027-01-11T00:00:00Z", "user": USER})
        if path == "/v1/auth/signup":
            return httpx.Response(409, json={"detail": "username already taken"})
        if path == "/v1/auth/logout":
            return httpx.Response(204)
        if path == "/v1/keywords":
            return httpx.Response(200, json=KEYWORDS)
        if not authorized and (path.startswith("/v1/users") or path.startswith("/v1/auth") or method == "POST"):
            return httpx.Response(401, json={"detail": "session expired or invalid: log in again"})
        if path == "/v1/auth/me":
            return httpx.Response(200, json=USER)
        if path == "/v1/users/u1/subscriptions":
            return httpx.Response(200, json=SUBS)
        if path == "/v1/users/u1/feed":
            return httpx.Response(200, json={"events": [FEED_EVENT]})
        if path == "/v1/users/u1/today":
            return httpx.Response(200, json={"events": [TODAY_EVENT]})
        if path == "/v1/users/u1/interests" and method == "GET":
            return httpx.Response(200, json=INTERESTS)
        if path == "/v1/users/u1/interests:import":
            return httpx.Response(200, json={"items": []})
        if path == "/v1/users/u1/onboarding:complete":
            return httpx.Response(200, json={**USER, "onboarded_at": "2026-12-12T00:00:00Z"})
        if path == "/v1/users/u1/conversations":
            convo = {"id": "c1", "title": "", "created_at": "x", "updated_at": "x"}
            return httpx.Response(201 if method == "POST" else 200, json=convo if method == "POST" else [convo])
        if path == "/v1/users/u1/conversations/c1/messages":
            return httpx.Response(200, json={"message": {"role": "assistant", "content": "E_1", "created_at": "x"},
                                             "cited_events": CITED, "pending_job": None})
        if path == "/v1/users/u1/conversations/c1" and method == "GET":
            return httpx.Response(200, json={"conversation": {"id": "c1"}, "messages": [], "pending_job": None,
                                             "cited_events": []})
        if path == "/v1/users/u1/password":
            return httpx.Response(403, json={"detail": "current password is wrong"})
        if path == "/v1/users/u1/companies" and method == "PUT":
            return httpx.Response(200, json={"id": "c2", "name": "OpenAI"})
        if path == "/v1/users/u1" and method == "PATCH":
            return httpx.Response(200, json={**USER, **json.loads(request.content)})
        if path.startswith("/v1/users/u1"):
            return httpx.Response(204)
        if path == "/v1/events":
            return httpx.Response(200, json={"events": []})
        if path.startswith("/v1/events/"):
            return httpx.Response(200, json=STORED)
        if path in ("/v1/jobs", "/v1/jobs:subscriptions"):
            return httpx.Response(202, json={"job_id": "j2", "status": "queued"})
        return httpx.Response(500, text="boom")

    return TellMeClient("http://api.test", transport=httpx.MockTransport(handler)), calls


def test_login_and_token_per_call(auth_api):
    client, calls = auth_api
    with pytest.raises(AuthError, match="invalid username or password"):
        client.login("ana", "wrong")
    opened = client.login("ana", "password-123")
    assert opened["token"] == "t1"
    assert "authorization" not in calls[-1].headers  # login itself sends no token
    assert client.me("t1") == USER and calls[-1].headers["authorization"] == "Bearer t1"
    client.list_keywords()
    assert "authorization" not in calls[-1].headers  # the shared client never keeps a token
    with pytest.raises(AuthError):
        client.me("expired")


def test_user_calls(auth_api):
    client, calls = auth_api
    assert client.get_subscriptions("t1", "u1") == SUBS
    assert client.get_feed("t1", "u1", limit=5, offset=10) == [FEED_EVENT]
    assert dict(calls[-1].url.params) == {"limit": "5", "offset": "10"}
    assert client.subscribe_keyword("t1", "u1", "medtop:04") is None  # 204
    assert calls[-1].method == "PUT" and calls[-1].url.path == "/v1/users/u1/keywords/medtop:04"
    client.unsubscribe_location("t1", "u1", "US-CA")
    assert calls[-1].method == "DELETE"
    assert client.subscribe_company("t1", "u1", "OpenAI")["id"] == "c2"
    assert json.loads(calls[-1].content) == {"name": "OpenAI"}
    assert client.update_user("t1", "u1", user_language="fr")["user_language"] == "fr"
    with pytest.raises(ApiError, match="403.*current password is wrong") as wrong:
        client.change_password("t1", "u1", "bad", "new-password")
    assert not isinstance(wrong.value, AuthError)  # a wrong password must not end the session
    client.delete_user("t1", "u1")
    client.logout("t1")
    with pytest.raises(ApiError, match="409.*taken"):
        client.signup("ana", "password-123")
    assert client.submit_job(["q"], "pd", "en", token="t1")["job_id"] == "j2"
    assert calls[-1].headers["authorization"] == "Bearer t1"
    assert client.submit_subscription_job("pw", "en", "t1")["job_id"] == "j2"
    assert json.loads(calls[-1].content) == {"time_range": "pw", "language": "en"}
    with pytest.raises(AuthError):
        client.submit_job(["q"], "pd", "en")  # a paid build without a session


def test_account_and_feed_views():
    assert views.account_markdown(USER) == "Logged in as **ana** (MY · en)"
    assert views.account_markdown({**USER, "country_code": None, "user_language": None}) == "Logged in as **ana**"
    assert views.country_choices(LOCATIONS) == [("Not set", ""), ("United States (US)", "US")]
    assert views.follow_location_choices(LOCATIONS) == [("United States (US)", "US"), (" California (US-CA)", "US-CA")]
    assert views.follow_keyword_choices(KEYWORDS) == [("economy", "medtop:04"), (" interest rates", "medtop:0401")]
    assert views.matched_by_text(FEED_EVENT["matched_by"]) == "company: Nvidia, location: California"
    rows = views.feed_rows([FEED_EVENT])
    assert rows[0][2] == "Rate cut" and rows[0][-1] == "company: Nvidia, location: California"
    assert len(views.FEED_COLUMNS) == len(rows[0])
    assert views.subscription_choices(SUBS) == {"keywords": [("economy › interest rates", "medtop:0401")],
                                                "locations": [("California (US-CA)", "US-CA")],
                                                "companies": [("Nvidia", "c1")]}
    md = views.subscriptions_markdown(SUBS)
    assert "**Companies:** Nvidia" in md and "**Locations:** California (US-CA)" in md
    assert "follow nothing" in views.subscriptions_markdown({"keywords": [], "locations": [], "companies": []})


def test_build_ui_with_secret(auth_api):
    assert isinstance(build_ui(auth_api[0], session_secret="s"), gr.Blocks)


TODAY_EVENT = {**STORED, "title": "B", "importance_score": 0.9, "rank": 0.98,
               "matched_by": [{"type": "location", "label": "Texas", "how": "learned"}]}
INTERESTS = {"pinned": SUBS, "learned": [{"type": "location", "key": "US-TX", "label": "Texas", "score": 2.345}]}


def test_events_send_the_token_only_when_given(auth_api):
    client, calls = auth_api
    client.list_events(limit=1)
    assert "authorization" not in calls[-1].headers
    client.list_events(limit=1, token="t1")
    assert calls[-1].headers["authorization"] == "Bearer t1"
    client.get_event("e1", token="t1")
    assert calls[-1].headers["authorization"] == "Bearer t1"


def test_interest_and_today_calls(auth_api):
    client, calls = auth_api
    client.get_today("t1", "u1", since="2026-12-11T00:00:00Z")
    assert calls[-1].url.path == "/v1/users/u1/today" and calls[-1].url.params["since"] == "2026-12-11T00:00:00Z"
    client.complete_onboarding("t1", "u1")
    assert calls[-1].method == "POST" and calls[-1].url.path == "/v1/users/u1/onboarding:complete"
    client.forget_interest("t1", "u1", "location", "US-TX")
    assert calls[-1].method == "DELETE" and calls[-1].url.path == "/v1/users/u1/interests/location/US-TX"
    client.import_interests("t1", "u1", "TELLME-INTERESTS v1")
    assert json.loads(calls[-1].content) == {"text": "TELLME-INTERESTS v1"}
    with pytest.raises(ApiError):  # the fake answers 409; the body is what matters
        client.signup("bob", "password-123", email="bob@x.com")
    assert json.loads(calls[-1].content)["email"] == "bob@x.com"


def test_today_and_interest_views():
    [row] = views.today_rows([TODAY_EVENT])
    assert row[0] == "B" and row[2:] == ["0.90", "0.98", "Texas (learned)"] and len(row) == len(views.TODAY_COLUMNS)
    report = views.import_report_markdown([{"type": "company", "text": "Nvidia", "status": "added"},
                                           {"type": "topic", "text": "zzz", "status": "not_matched"}])
    assert "Added 1" in report and "zzz" in report and "Not matched" in report
    md = views.interests_markdown(INTERESTS)
    assert "Nvidia" in md and "Texas (2.3)" in md
    assert "nothing learned yet" in views.interests_markdown({"pinned": SUBS, "learned": []})


def test_build_ui_with_a_new_user(auth_api):
    assert isinstance(build_ui(auth_api[0], session_secret="s"), gr.Blocks)
    assert views.needs_onboarding({**USER, "onboarded_at": None})
    assert not views.needs_onboarding({**USER, "onboarded_at": "2026-12-12T00:00:00Z"})


CITED = [{"ref": "E_1", "id": "e1", "title": "CA chips", "start": "2026-12-11T09:00:00+00:00",
          "end": "2026-12-11T10:00:00+00:00"}]


def test_chat_views():
    assert views.link_refs("See E_1 and E_9", CITED) == "See **CA chips** (2026-12-11) and E_9"
    history = views.chat_history([{"role": "user", "content": "hi", "created_at": "x"},
                                  {"role": "tool", "content": "{}", "created_at": "x"},
                                  {"role": "assistant", "content": "About E_1.", "created_at": "x"}], CITED)
    assert history == [{"role": "user", "content": "hi"},
                       {"role": "assistant", "content": "About **CA chips** (2026-12-11)."}]
    assert views.cited_rows(CITED) == [["CA chips", "2026-12-11"]]


def test_chat_calls(auth_api):
    client, calls = auth_api
    client.send_message("t1", "u1", "c1", "nvidia news?")
    assert calls[-1].method == "POST" and calls[-1].url.path == "/v1/users/u1/conversations/c1/messages"
    assert json.loads(calls[-1].content) == {"content": "nvidia news?"}
    assert calls[-1].headers["authorization"] == "Bearer t1"
    assert client.create_conversation("t1", "u1")["id"] == "c1"
    assert client.list_conversations("t1", "u1")[0]["id"] == "c1"
    assert client.get_conversation("t1", "u1", "c1")["pending_job"] is None
    client.delete_conversation("t1", "u1", "c1")
    assert calls[-1].method == "DELETE" and calls[-1].url.path == "/v1/users/u1/conversations/c1"
