# TellMe UI

Gradio UI for the TellMe API. It talks to the backend over HTTP only.

```sh
uv sync
uv run gradio-ui                                        # http://127.0.0.1:7860 (GRADIO_SERVER_PORT to change); API at TELLME_API_URL, default http://127.0.0.1:8000
uv run pytest                                           # fakes the API, no backend needed
uv run ruff check src tests
```

- **Account:** sign up (with an optional email for the daily digest), log in, log out, edit the profile and email, change the password, delete the account. The session is kept in the browser (encrypted local storage), so a reload stays logged in; set `TELLME_UI_SECRET` to keep sessions across UI restarts. The token is dropped on logout and whenever the API answers 401.
- **Today:** stored events of the last 24 hours ranked by what you follow (pinned) and what you read and ask about (learned), with why each matched; select a row for details.
- **My interests:** follow or unfollow IPTC keywords, countries / states and companies; see and forget learned interests; copy a prompt for your own AI assistant and import its `TELLME-INTERESTS v1` answer. A new account sees only this step (follow at least three, then **Done**) until it is onboarded.
- **Chat:** conversations with the TellMe agent over stored events and articles; cited events are listed below the chat (select one for details). It can follow topics for you and, when nothing is stored, start a small paid news search; the tab polls until the agent's follow-up answer arrives.
- While logged in, Events-tab filters and opened events are sent with the session token, so the API learns from them silently.
- **Build:** needs a login. Starts a build through `POST /v1/jobs` (or from the companies and places you follow) and polls it until it finishes. Each build calls paid search and LLM APIs.
- **Events:** browses events already in the database (no web search, no LLM calls), newest first, filtered by date range, IPTC keyword (with the keywords below it) and minimum importance. Select a row for the summary, keywords and article links.

Uses `/v1/auth/*`, `/v1/users/{id}/...`, `GET /v1/events`, `GET /v1/events/{id}`, `GET /v1/interests:export-prompt`, `/v1/users/{id}/conversations...`, `GET /v1/keywords`, `GET /v1/locations`, `GET /v1/companies`, `POST /v1/jobs`, `POST /v1/jobs:subscriptions`, `GET /v1/jobs/{id}`. Keep it on localhost: it assumes a trusted, single-user browser profile.
