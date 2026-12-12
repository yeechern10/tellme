# TellMe UI

Gradio UI for the TellMe API. It talks to the backend over HTTP only.

```sh
uv sync
uv run gradio-ui                                        # http://127.0.0.1:7860 (GRADIO_SERVER_PORT to change); API at TELLME_API_URL, default http://127.0.0.1:8000
uv run pytest                                           # fakes the API, no backend needed
uv run ruff check src tests
```

- **Account:** sign up, log in, log out, edit the profile, change the password, delete the account. The session is kept in the browser (encrypted local storage), so a reload stays logged in; set `TELLME_UI_SECRET` to keep sessions across UI restarts. The token is dropped on logout and whenever the API answers 401.
- **My feed:** stored events matching what you follow, with what each one matched, paged; select a row for details.
- **My subscriptions:** follow or unfollow IPTC keywords, countries / states and companies.
- **Build:** needs a login. Starts a build through `POST /v1/jobs` (or from the companies and places you follow) and polls it until it finishes. Each build calls paid search and LLM APIs.
- **Events:** browses events already in the database (no web search, no LLM calls), newest first, filtered by date range, IPTC keyword (with the keywords below it) and minimum importance. Select a row for the summary, keywords and article links.

Uses `/v1/auth/*`, `/v1/users/{id}/...`, `GET /v1/events`, `GET /v1/events/{id}`, `GET /v1/keywords`, `GET /v1/locations`, `GET /v1/companies`, `POST /v1/jobs`, `POST /v1/jobs:subscriptions`, `GET /v1/jobs/{id}`. Keep it on localhost: it assumes a trusted, single-user browser profile.
