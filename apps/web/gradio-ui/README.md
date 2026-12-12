# TellMe UI

Gradio UI for the TellMe API. It talks to the backend over HTTP only.

```sh
uv sync
uv run gradio-ui                                        # http://127.0.0.1:7860 (GRADIO_SERVER_PORT to change); API at TELLME_API_URL, default http://127.0.0.1:8000
uv run pytest                                           # fakes the API, no backend needed
uv run ruff check src tests
```

- **Build:** starts a build through `POST /v1/jobs` and polls it until it finishes. Each build calls paid search and LLM APIs.
- **Events:** browses events already in the database (no web search, no LLM calls), newest first, filtered by date range, IPTC keyword (with the keywords below it) and minimum importance. Select a row for the summary, keywords and article links.

Uses `GET /v1/events`, `GET /v1/events/{id}`, `GET /v1/keywords`, `POST /v1/jobs`, `GET /v1/jobs/{id}`. There is no authentication; keep it on localhost.
