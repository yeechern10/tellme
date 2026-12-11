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
| Database | Postgres 18 + pgvector 0.8.7 (`pgvector/pgvector:0.8.7-pg18-trixie`), ltree, psycopg 3 + `psycopg_pool` + `pgvector` (Python adapter) |
| News search | Brave (`SEARCH_API=brave`; Serper is not implemented) |
| Article fetching | cloudscraper + trafilatura |
| Testing / lint | pytest, pytest-mock, testcontainers (pgvector), ruff; GitHub Actions |
| Scheduling | Apache Airflow 3.4.0 (LocalExecutor, own Postgres 16) |
| UI | Gradio (`apps/web/gradio-ui`, its own uv project; scaffold only) |

Default models: agents `deepseek` / `deepseek-flash`; judgers `ollama` / `gemma4:e4b`; chat agent `ollama` / `maternion/minicpm5:2b`. Code defaults: agent temperature 0.2, judger temperature 0, 3 attempts per call. The owner's `.env` overrides some of these: `AGENT_TEMPERATURE = 0.2`, `JUDGER_TEMPERATURE = 1.0`, `AGENT_MAX_RETRIES = 10`, `JUDGER_MAX_RETRIES = 30` (B0 and B1 ran with these).

## Hard constraints

Claude stops and asks before any change that would break one of these.

- LLMs never receive database UUIDs, only short refs (`A_n`, `E_n`).
- Existing prompt version files are never edited; changes go in a new `vX.Y.Z.txt` with a CHANGELOG entry.
- Judger scoring runs in the background and never blocks the `/v1/events:build` response.
- `POST /v1/events:build` request and response shapes stay compatible with the Airflow DAG. (The job API was added beside it, not in its place.)
- Settings load from `apps/back/.env`; per-step model settings fall back to the global `AGENT_*` / `JUDGER_*`.

## Runtime

- API: `uv run tellme` on `0.0.0.0:8000`, single worker, reload on. Container: `apps/back/docker/Dockerfile` (uv image, runs `uv sync --frozen` at start).
- Postgres: port 5432, database `tellme_db`; schema from `apps/back/sql/init.sql` on first container start, then `uv run migrate` applies `sql/migrations/` (tracked in `schema_migrations`). The API holds a connection pool of up to `DB_POOL_MAX_SIZE` (default 6 = `EVENT_CONCURRENCY` 4 + 2) connections, opened at startup (startup fails within 10 s if Postgres is unreachable). Compose reads `POSTGRES_ADMIN` / `POSTGRES_ADMIN_PASSWORD`.
- Airflow: `apps/dags`, UI on `127.0.0.1:8080`. It calls the API at `TELLME_EVENTS_BUILD_URL` (default `http://host.docker.internal:8000/v1/events:build`) with a 900 s timeout and emails the result over SMTP (`TELLME_EMAIL_*`).
- The embedding model and tokenizer load at API startup; the first start downloads them from Hugging Face. Embedding runs on CPU (no GPU on the dev machine).
- The API refuses to start while a migration in `sql/migrations/` is pending. Jobs (`build_jobs` table): `JOB_WORKERS` 1, `JOB_RETENTION_DAYS` 30.
- Concurrency and limits (settings, `.env` overrides): `EVENT_CONCURRENCY` 4, `FETCH_CONCURRENCY` 8, `FETCH_PER_HOST` 2, `FETCH_TOTAL_TIMEOUT_SECONDS` 180, `LLM_TIMEOUT_SECONDS` 120, `OLLAMA_NUM_CTX` 16384, `AGENT_MAX_RETRIES` / `JUDGER_MAX_RETRIES` 3 (were 10 / 30).
- Logs: `apps/back/logs/<logger>.log`.

## Testing layout

- pytest in `apps/back/tests/`: `unit/` (no network/DB), `db/` and `pipeline/` (fresh pgvector DB per test via testcontainers; Docker required, otherwise skipped). Markers: `characterization`, `target`, `db`. Ruff on a narrow rule set (`E4,E7,E9,F,B`), configured in `apps/back/pyproject.toml`.
- CI: `.github/workflows/backend-ci.yml` runs ruff and pytest on pushes/PRs that touch `apps/back`.
- Hard-constraint guards in tests: prompt-file hash manifest (`tests/unit/prompt_hashes.json`), settings fallbacks, no DB UUIDs in any LLM message, judgers queued but not run before the pipeline returns.
- `apps/back/tests/smoke_event_api.py` (`uv run test-event-api --num N`): smoke test that POSTs random leaf keywords from the DB to a running server and prints the result.
- `apps/back/tests/*.ipynb`, `notebook/langfuse.ipynb`: manual exploration.
- Agent quality is measured by the background LLM judgers (Langfuse score `overall_score`) and by retry counts (`total_attempts`). `uv run baseline` (`apps/back/tools/baseline.py`) replays a recorded search/fetch sample with live LLMs into a throwaway `tellme_baseline` DB and writes metrics to `apps/back/baselines/results/`; `uv run baseline compare <before.json> <after.json>` prints them side by side (since Phase 4 the summary and keyword stage times are summed over event threads, not wall time; total latency is wall time) and stars changes outside the before run range; samples stay local (`baselines/samples/`, git-ignored).

## Current baselines

> TODO (owner): fill in from real runs. Do not estimate. Use `uv run baseline record` once, then `uv run baseline run --sample <name> --runs 3`; copy the means from the printed summary and cite the result file in `apps/back/baselines/results/`.

Baseline B0: 2026-12-11, commit `8fe766a` (pipeline code equal to `main` `ab6a238` apart from unused-import removal). Sample `daily-2026-12-11` (the DAG's 3 queries, `pd`, 44 articles, 27 with full text, sha256 `cd5bbc85…`), 3 runs. Agents `deepseek`/`deepseek-flash`, temperature 0.2 from `.env` (code default 1; prompts: grouping v1.0.0, resolution v1.1.1, summary v1.0.0, keywords v1.0.0). Judgers `ollama`/`gemma4:e4b`, temperature 1, all v3.0.0. Result file: `apps/back/baselines/results/20261211T052838Z-daily-2026-12-11.json`.

| Metric | Value | Measured on (date, models, prompt versions) |
|---|---|---|
| Article grouping judger `overall_score` (mean) | 0.93 (n=3) | B0 |
| Event resolution judger `overall_score` (mean) | 0.922 (n=16) | B0 |
| Event summary judger `overall_score` (mean) | 0.889 (n=13) | B0 |
| Keyword matching judger `overall_score` (mean) | 0.835 (n=13) | B0 |
| Mean `total_attempts` per agent call | 1.0 for every step | B0 |
| Pipeline latency, replayed sample (search/fetch not included) | mean 377 s (370–386); collect stage 344 s, LLM stages 32 s | B0 |
| Events per run | mean 4.3 (2–8) | B0 |
| Tokens per run (in / out) | grouping 4,084 / 1,094; resolution 14,766 / 889; summary 22,417 / 1,739; keywords 5,299 / 1,021 | B0 |
| Failure rate | 0 of 3 runs, 0 judger failures | B0 |
| Live `/v1/events:build` latency for the DAG's request | not measured: live search results vary. Recording the sample's search + fetch alone took ~9 min. | |

Run B1: 2026-12-11, commit `72ebbb0` (after Phases 1–4), same sample, same models, temperatures and prompt versions as B0, 3 runs. Result file: `apps/back/baselines/results/20261211T121122Z-daily-2026-12-11.json`. Compared with `uv run baseline compare`:

| Metric | B0 | B1 |
|---|---|---|
| Latency, replayed sample (wall) | 377 s (370–386) | 97 s (95–100) |
| Collect stage (mostly embedding in a replay) | 344 s | 79 s |
| Judger means: grouping / resolution / summary / keywords | 0.93 / 0.922 / 0.889 / 0.835 | 0.933 / 0.902 / 0.90 / 0.852 (all inside B0's run ranges) |
| Attempts per agent call | 1.0 | 1.0 |
| Events per run | 4.3 (2–8) | 3.0 (3–3) |
| Failure rate | 0 of 3 | 0 of 3 |

B1 summary scores are not strictly comparable with B0 (the summary input changed in Phase 1). B1 summary and keyword stage times are summed over event threads.

Run B2: 2026-12-11, commit `a2306b5` (after Phase 6), same sample and settings, 3 runs. Result file: `apps/back/baselines/results/20261211T135555Z-daily-2026-12-11.json`. Grouping marked 10–15 of the 44 articles uncertain in each run; before Phase 6 they were dropped, now the `uncertain_resolution` step placed all but 1 (in total over 3 runs).

| Metric | B1 | B2 |
|---|---|---|
| Latency, replayed sample (wall) | 97 s | 123 s (120–128) |
| Events per run | 3.0 | 12.0 (11–13) |
| Judger means: grouping / resolution / summary / keywords / uncertain | 0.933 / 0.902 / 0.90 / 0.852 / – | 0.92 / 0.914 / 0.904 / 0.849 / 0.892 |
| Attempts per agent call | 1.0 | 1.0 |
| Tokens per run (in / out), summary / keywords / uncertain | 21,268 / 1,261; 3,646 / 717; – | 37,621 / 4,284; 14,033 / 2,717; 8,782 / 1,020 |

More events mean more summary and keyword calls, which is most of the added latency and tokens. B2 ran before the fix in the next commit (each uncertain call now also sees the events the previous call created); in B2 the second call of a run could create duplicates, e.g. three events for one Nvidia 10-Q filing.
