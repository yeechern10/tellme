"""HTTP client for the TellMe API. The UI talks to the backend only through this; it never touches the DB."""

from typing import Any, Optional

import httpx


class ApiError(RuntimeError):
    """The API could not be reached or answered with an error; the message is shown to the user."""


class TellMeClient:
    def __init__(self, base_url: str, timeout: float = 30.0, transport: Optional[httpx.BaseTransport] = None):
        self.base_url = base_url.rstrip("/")
        self._http = httpx.Client(base_url=self.base_url, timeout=timeout, transport=transport)

    def _request(self, method: str, path: str, **kwargs) -> Any:
        try:
            response = self._http.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            raise ApiError(f"Cannot reach the TellMe API at {self.base_url}: {exc}") from exc
        if response.status_code >= 400:
            try:
                detail = response.json().get("detail", response.text)
            except ValueError:
                detail = response.text
            raise ApiError(f"API error {response.status_code} on {method} {path}: {detail}")
        return response.json()

    def list_events(self, limit: int = 20, offset: int = 0, since: Optional[str] = None,
                    until: Optional[str] = None, keyword: Optional[str] = None,
                    min_importance: Optional[float] = None, location: Optional[str] = None,
                    company: Optional[str] = None) -> list[dict]:
        params = {"limit": limit, "offset": offset, "since": since, "until": until, "keyword": keyword,
                  "min_importance": min_importance, "location": location, "company": company}
        return self._request("GET", "/v1/events", params={k: v for k, v in params.items() if v is not None})["events"]

    def get_event(self, event_id: str) -> dict:
        return self._request("GET", f"/v1/events/{event_id}")

    def list_keywords(self, used: bool = True) -> list[dict]:
        return self._request("GET", "/v1/keywords", params={"used": used})

    def list_locations(self, used: bool = True) -> list[dict]:
        return self._request("GET", "/v1/locations", params={"used": used})

    def list_companies(self, used: bool = True) -> list[dict]:
        return self._request("GET", "/v1/companies", params={"used": used, "limit": 1000})

    def submit_job(self, query_list: list[str], time_range: str, language: str) -> dict:
        return self._request("POST", "/v1/jobs",
                             json={"query_list": query_list, "time_range": time_range, "language": language})

    def get_job(self, job_id: str) -> dict:
        return self._request("GET", f"/v1/jobs/{job_id}")
