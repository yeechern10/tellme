# Project context

How the system works (pipeline, agent pattern, prompts, DB) is in the root `CLAUDE.md`. This file holds the facts that pin the project down: stack, constraints, runtime, testing, baselines.

## Tech stack

| Area | Choice |
|---|---|
| Language / packaging | Python 3.13 (`.python-version`), uv, setuptools build backend |
| API | FastAPI + uvicorn |
| LLM orchestration | LangChain 1.x (`langchain-ollama`, `langchain-deepseek`, `langchain-openai`) |
| Observability | Langfuse 5 (traces, attempt scores, judger scores) |
| Embeddings | `BAAI/bge-m3` via `langchain-huggingface` (sentence-transformers) |
| Database | Postgres 18 + pgvector 0.8.7 (`pgvector/pgvector:0.8.7-pg18-trixie`), ltree, psycopg 3 |
| News search | Brave or Serper |
| Article fetching | cloudscraper + trafilatura (selenium, playwright are dependencies but unused) |
| Testing / lint | pytest, pytest-mock, testcontainers (pgvector), ruff; GitHub Actions |
| Scheduling | Apache Airflow 3.4.0 (LocalExecutor, own Postgres 16) |
| UI | Gradio (`apps/web/gradio-ui`, scaffold only) |

Default models: agents `deepseek` / `deepseek-flash`; judgers `ollama` / `gemma4:e4b`; chat agent `ollama` / `maternion/minicpm5:2b`.

## Hard constraints

Claude stops and asks before any change that would break one of these.

- LLMs never receive database UUIDs, only short refs (`A_n`, `E_n`).
- Existing prompt version files are never edited; changes go in a new `vX.Y.Z.txt` with a CHANGELOG entry.
- Judger scoring runs in the background and never blocks the `/v1/events:build` response.
- `POST /v1/events:build` request and response shapes stay compatible with the Airflow DAG.
- Settings load from `apps/back/.env`; per-step model settings fall back to the global `AGENT_*` / `JUDGER_*`.

## Runtime

- API: `uv run tellme` on `0.0.0.0:8000`, single worker, reload on. Container: `apps/back/docker/Dockerfile` (uv image, runs `uv sync --frozen` at start).
- Postgres: port 5432, database `tellme_db`; schema from `apps/back/sql/init.sql` on first container start, then `uv run migrate` applies `sql/migrations/` (tracked in `schema_migrations`). Compose reads `POSTGRES_ADMIN` / `POSTGRES_ADMIN_PASSWORD`.
- Airflow: `apps/dags`, UI on `127.0.0.1:8080`. It calls the API at `TELLME_EVENTS_BUILD_URL` (default `http://host.docker.internal:8000/v1/events:build`) with a 900 s timeout and emails the result over SMTP (`TELLME_EMAIL_*`).
- The embedding model and tokenizer load at API startup; the first start downloads them from Hugging Face.
- Logs: `apps/back/logs/<logger>.log`.

## Testing layout

- pytest in `apps/back/tests/`: `unit/` (no network/DB), `db/` and `pipeline/` (fresh pgvector DB per test via testcontainers; Docker required, otherwise skipped). Markers: `characterization`, `target`, `db`. Ruff on a narrow rule set (`E4,E7,E9,F,B`), configured in `apps/back/pyproject.toml`.
- CI: `.github/workflows/backend-ci.yml` runs ruff and pytest on pushes/PRs that touch `apps/back`.
- Hard-constraint guards in tests: prompt-file hash manifest (`tests/unit/prompt_hashes.json`), settings fallbacks, no DB UUIDs in any LLM message, judgers queued but not run before the pipeline returns.
- `apps/back/tests/smoke_event_api.py` (`uv run test-event-api --num N`): smoke test that POSTs random leaf keywords from the DB to a running server and prints the result.
- `apps/back/tests/*.ipynb`, `notebook/langfuse.ipynb`: manual exploration.
- Agent quality is measured by the background LLM judgers (Langfuse score `overall_score`) and by retry counts (`total_attempts`). `uv run baseline` (`apps/back/tools/baseline.py`) replays a recorded search/fetch sample with live LLMs into a throwaway `tellme_baseline` DB and writes metrics to `apps/back/baselines/results/`; samples stay local (`baselines/samples/`, git-ignored).

## Current baselines

> TODO (owner): fill in from real runs. Do not estimate. Use `uv run baseline record` once, then `uv run baseline run --sample <name> --runs 3`; copy the means from the printed summary and cite the result file in `apps/back/baselines/results/`.

| Metric | Value | Measured on (date, models, prompt versions) |
|---|---|---|
| Article grouping judger `overall_score` (mean) | | |
| Event resolution judger `overall_score` (mean) | | |
| Event summary judger `overall_score` (mean) | | |
| Keyword matching judger `overall_score` (mean) | | |
| Mean `total_attempts` per agent call | | |
| `/v1/events:build` latency for the DAG's daily request | | |
