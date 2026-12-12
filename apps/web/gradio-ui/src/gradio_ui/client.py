"""HTTP client for the TellMe API. The UI talks to the backend only through this; it never touches the DB."""

from typing import Any, Optional

import httpx


class ApiError(RuntimeError):
    """The API could not be reached or answered with an error; the message is shown to the user."""


class AuthError(ApiError):
    """401: the session token is missing, expired or revoked (or a login failed). The UI drops its session."""


class TellMeClient:
    def __init__(self, base_url: str, timeout: float = 30.0, transport: Optional[httpx.BaseTransport] = None):
        self.base_url = base_url.rstrip("/")
        self._http = httpx.Client(base_url=self.base_url, timeout=timeout, transport=transport)

    def _request(self, method: str, path: str, token: Optional[str] = None, **kwargs) -> Any:
        """`token` is sent per call as a bearer header; the shared client never keeps one (many UI sessions)."""
        if token:
            kwargs["headers"] = {**kwargs.get("headers", {}), "Authorization": f"Bearer {token}"}
        try:
            response = self._http.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            raise ApiError(f"Cannot reach the TellMe API at {self.base_url}: {exc}") from exc
        if response.status_code >= 400:
            try:
                detail = response.json().get("detail", response.text)
            except ValueError:
                detail = response.text
            if response.status_code == 401:
                raise AuthError(str(detail))
            raise ApiError(f"API error {response.status_code} on {method} {path}: {detail}")
        if response.status_code == 204 or not response.content:
            return None
        return response.json()

    def list_events(self, limit: int = 20, offset: int = 0, since: Optional[str] = None,
                    until: Optional[str] = None, keyword: Optional[str] = None,
                    min_importance: Optional[float] = None, location: Optional[str] = None,
                    company: Optional[str] = None, token: Optional[str] = None) -> list[dict]:
        """With a token, the API also learns from the filters (silently); without one nothing is recorded."""
        params = {"limit": limit, "offset": offset, "since": since, "until": until, "keyword": keyword,
                  "min_importance": min_importance, "location": location, "company": company}
        return self._request("GET", "/v1/events", token=token,
                             params={k: v for k, v in params.items() if v is not None})["events"]

    def get_event(self, event_id: str, token: Optional[str] = None) -> dict:
        return self._request("GET", f"/v1/events/{event_id}", token=token)

    def list_keywords(self, used: bool = True) -> list[dict]:
        return self._request("GET", "/v1/keywords", params={"used": used})

    def list_locations(self, used: bool = True) -> list[dict]:
        return self._request("GET", "/v1/locations", params={"used": used})

    def list_companies(self, used: bool = True) -> list[dict]:
        return self._request("GET", "/v1/companies", params={"used": used, "limit": 1000})

    def list_all_locations(self) -> list[dict]:
        return self._request("GET", "/v1/locations")

    def submit_job(self, query_list: list[str], time_range: str, language: str, token: Optional[str] = None) -> dict:
        return self._request("POST", "/v1/jobs", token=token,
                             json={"query_list": query_list, "time_range": time_range, "language": language})

    def submit_subscription_job(self, time_range: str, language: str, token: str) -> dict:
        return self._request("POST", "/v1/jobs:subscriptions", token=token,
                             json={"time_range": time_range, "language": language})

    # ---------- accounts ----------

    def signup(self, username: str, password: str, country_code: Optional[str] = None,
               user_language: Optional[str] = None, email: Optional[str] = None) -> dict:
        """{token, expires_at, user}"""
        body = {"username": username, "password": password, "country_code": country_code or None,
                "user_language": user_language or None, "email": email or None}
        return self._request("POST", "/v1/auth/signup", json=body)

    def login(self, username: str, password: str) -> dict:
        return self._request("POST", "/v1/auth/login", json={"username": username, "password": password})

    def logout(self, token: str) -> None:
        self._request("POST", "/v1/auth/logout", token=token)

    def me(self, token: str) -> dict:
        return self._request("GET", "/v1/auth/me", token=token)

    def update_user(self, token: str, user_id: str, **fields) -> dict:
        return self._request("PATCH", f"/v1/users/{user_id}", token=token, json=fields)

    def change_password(self, token: str, user_id: str, current_password: str, new_password: str) -> None:
        self._request("PUT", f"/v1/users/{user_id}/password", token=token,
                      json={"current_password": current_password, "new_password": new_password})

    def delete_user(self, token: str, user_id: str) -> None:
        self._request("DELETE", f"/v1/users/{user_id}", token=token)

    def get_subscriptions(self, token: str, user_id: str) -> dict:
        return self._request("GET", f"/v1/users/{user_id}/subscriptions", token=token)

    def subscribe_keyword(self, token: str, user_id: str, source_id: str) -> None:
        self._request("PUT", f"/v1/users/{user_id}/keywords/{source_id}", token=token)

    def unsubscribe_keyword(self, token: str, user_id: str, source_id: str) -> None:
        self._request("DELETE", f"/v1/users/{user_id}/keywords/{source_id}", token=token)

    def subscribe_location(self, token: str, user_id: str, code: str) -> None:
        self._request("PUT", f"/v1/users/{user_id}/locations/{code}", token=token)

    def unsubscribe_location(self, token: str, user_id: str, code: str) -> None:
        self._request("DELETE", f"/v1/users/{user_id}/locations/{code}", token=token)

    def subscribe_company(self, token: str, user_id: str, name: str) -> dict:
        return self._request("PUT", f"/v1/users/{user_id}/companies", token=token, json={"name": name})

    def unsubscribe_company(self, token: str, user_id: str, company_id: str) -> None:
        self._request("DELETE", f"/v1/users/{user_id}/companies/{company_id}", token=token)

    def get_feed(self, token: str, user_id: str, limit: int = 20, offset: int = 0) -> list[dict]:
        return self._request("GET", f"/v1/users/{user_id}/feed", token=token,
                             params={"limit": limit, "offset": offset})["events"]

    def complete_onboarding(self, token: str, user_id: str) -> dict:
        """The user, now onboarded; 422 (ApiError) while they follow too few topics."""
        return self._request("POST", f"/v1/users/{user_id}/onboarding:complete", token=token)

    def get_today(self, token: str, user_id: str, since: Optional[str] = None) -> list[dict]:
        params = {"since": since} if since else {}
        return self._request("GET", f"/v1/users/{user_id}/today", token=token, params=params)["events"]

    def get_interests(self, token: str, user_id: str) -> dict:
        """{pinned: subscriptions, learned: [{type, key, label, score}]}"""
        return self._request("GET", f"/v1/users/{user_id}/interests", token=token)

    def forget_interest(self, token: str, user_id: str, topic_type: str, topic_key: str) -> None:
        self._request("DELETE", f"/v1/users/{user_id}/interests/{topic_type}/{topic_key}", token=token)

    def export_prompt(self) -> str:
        return self._request("GET", "/v1/interests:export-prompt")["prompt"]

    def import_interests(self, token: str, user_id: str, text: str) -> list[dict]:
        """[{type, text, status: added | already | not_matched}]; 422 without the TELLME-INTERESTS v1 header."""
        return self._request("POST", f"/v1/users/{user_id}/interests:import", token=token, json={"text": text})["items"]

    # ---------- chat ----------

    def create_conversation(self, token: str, user_id: str, title: Optional[str] = None) -> dict:
        return self._request("POST", f"/v1/users/{user_id}/conversations", token=token, json={"title": title})

    def list_conversations(self, token: str, user_id: str) -> list[dict]:
        return self._request("GET", f"/v1/users/{user_id}/conversations", token=token)

    def get_conversation(self, token: str, user_id: str, conversation_id: str) -> dict:
        """{conversation, messages, pending_job, cited_events}"""
        return self._request("GET", f"/v1/users/{user_id}/conversations/{conversation_id}", token=token)

    def send_message(self, token: str, user_id: str, conversation_id: str, content: str) -> dict:
        """{message, cited_events, pending_job}. A turn can take several model and tool calls: 180 s timeout."""
        return self._request("POST", f"/v1/users/{user_id}/conversations/{conversation_id}/messages", token=token,
                             json={"content": content}, timeout=180.0)

    def delete_conversation(self, token: str, user_id: str, conversation_id: str) -> None:
        self._request("DELETE", f"/v1/users/{user_id}/conversations/{conversation_id}", token=token)

    def get_job(self, job_id: str) -> dict:
        return self._request("GET", f"/v1/jobs/{job_id}")
