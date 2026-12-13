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
| Reference data | IPTC media topics (`data/iptc_media_topics_with_synonyms.json`); ISO 3166-1/3166-2 locations from `pycountry` (`uv run init-locations`) |
| Article fetching | cloudscraper + trafilatura |
| Testing / lint | pytest, pytest-mock, testcontainers (pgvector), ruff; GitHub Actions |
| Scheduling | Apache Airflow 3.4.0 (LocalExecutor, own Postgres 16) |
| UI | Gradio 6 (`apps/web/gradio-ui`, its own uv project; httpx client to the API, no DB access) |

Default models: agents `deepseek` / `deepseek-flash`; judgers `ollama` / `gemma4:e4b`; chat agent `ollama` / `maternion/minicpm5:2b`. Code defaults: agent temperature 0.2, judger temperature 0, 3 attempts per call. The owner's `.env` overrides some of these: `AGENT_TEMPERATURE = 0.2`, `JUDGER_TEMPERATURE = 1.0`, `AGENT_MAX_RETRIES = 10`, `JUDGER_MAX_RETRIES = 30` (B0 and B1 ran with these).

## Hard constraints

Claude stops and asks before any change that would break one of these.

- LLMs never receive database UUIDs, only short refs (`A_n`, `E_n`).
- Existing prompt version files are never edited; changes go in a new `vX.Y.Z.txt` with a CHANGELOG entry.
- Judger scoring runs in the background and never blocks the `/v1/events:build` response.
- `POST /v1/events:build` request and response shapes stay compatible with the Airflow DAG. (The job API was added beside it, not in its place.)
- Settings load from `apps/back/.env`; per-step model settings fall back to the global `AGENT_*` / `JUDGER_*`.

## Runtime

- API: `uv run tellme` on `127.0.0.1:8000`, single worker, reload on. Container: `apps/back/docker/Dockerfile` (multi-stage; dependencies installed at build time, CPU-only torch, non-root user `tellme`, uvicorn without reload, healthcheck on `/health`, Hugging Face cache in the `tellme-hf-cache` volume). Compose: API waits for a healthy Postgres; `admin` service (profile `tools`) for `migrate` / `init-keywords`; optional schema-less API user via `APP_DB_USER` / `APP_DB_PASSWORD`.
- Postgres: port 5432, database `tellme_db`; schema from `apps/back/sql/init.sql` on first container start, then `uv run migrate` applies `sql/migrations/` (tracked in `schema_migrations`). The API holds a connection pool of up to `DB_POOL_MAX_SIZE` (default 6 = `EVENT_CONCURRENCY` 4 + 2) connections, opened at startup (startup fails within 10 s if Postgres is unreachable). Compose reads `POSTGRES_ADMIN` / `POSTGRES_ADMIN_PASSWORD`.
- **Network boundary:** user routes (`/v1/users/...`) and paid job submits (`POST /v1/jobs`, `/v1/jobs:subscriptions`) need a session token; everything else (reads, `GET /v1/jobs/{id}`, `POST /v1/events:build` for the DAG) is open, so the API still listens on loopback only: standalone binds `127.0.0.1`, compose publishes `127.0.0.1:8000:8000` (inside the container uvicorn still binds `0.0.0.0` for the port mapping). On Docker Desktop, Airflow containers still reach it through `host.docker.internal:8000` in both modes (checked 2026-12-12 with probe servers; a non-loopback host address was refused). On a Linux Docker host, `host-gateway` does not reach host loopback, so the DAG would need the API on the same Docker network. Before exposing either mode to another host, put the open endpoints behind authentication too and move the in-memory login limiter somewhere shared if there is more than one process. The UI keeps the session token in the browser's local storage, which assumes a trusted, single-user browser profile.
- UI: `uv run gradio-ui` in `apps/web/gradio-ui`, `127.0.0.1:7860`, API at `TELLME_API_URL` (default `http://127.0.0.1:8000`; `localhost` can resolve to `::1`, where on this machine `wslrelay` or a Docker-published port may answer instead of the dev server).
- Airflow: `apps/dags`, UI on `127.0.0.1:8080`, secrets in the git-ignored `apps/dags/.env` (compose refuses to start without them). It calls the API at `TELLME_EVENTS_BUILD_URL` (default `http://host.docker.internal:8000/v1/events:build`) with a 900 s timeout and emails the result over SMTP (`TELLME_EMAIL_*`).
- The embedding model and tokenizer load at API startup; the first start downloads them from Hugging Face. Embedding runs on CPU (no GPU on the dev machine).
- The API refuses to start while a migration in `sql/migrations/` is pending. Jobs (`build_jobs` table): `JOB_WORKERS` 1, `JOB_RETENTION_DAYS` 30. Sessions: `SESSION_TTL_DAYS` 30, expired and revoked ones deleted at startup; failed logins `LOGIN_MAX_FAILURES_PER_ACCOUNT` 10 / `LOGIN_MAX_FAILURES_PER_IP` 50 per `LOGIN_FAILURE_WINDOW_SECONDS` 900 (signups count against the IP).
- Concurrency and limits (settings, `.env` overrides): `EVENT_CONCURRENCY` 4 (8 measured in B3: no gain), `FETCH_CONCURRENCY` 8, `FETCH_PER_HOST` 2, `FETCH_TOTAL_TIMEOUT_SECONDS` 180, `LLM_TIMEOUT_SECONDS` 120, `OLLAMA_NUM_CTX` 16384, `AGENT_MAX_RETRIES` / `JUDGER_MAX_RETRIES` 3 (were 10 / 30).
- Logs: `apps/back/logs/<logger>.log`.

## Testing layout

- pytest in `apps/back/tests/`: `unit/` (no network/DB), `db/` and `pipeline/` (fresh pgvector DB per test via testcontainers; Docker required, otherwise skipped). Markers: `characterization`, `target`, `db`. Ruff on a narrow rule set (`E4,E7,E9,F,B`), configured in `apps/back/pyproject.toml`.
- CI: `.github/workflows/backend-ci.yml` runs ruff and pytest on pushes/PRs that touch `apps/back`; `ui-ci.yml` does the same for `apps/web/gradio-ui` (its tests fake the API, no backend or Docker).
- Hard-constraint guards in tests: prompt-file hash manifest (`tests/unit/prompt_hashes.json`), settings fallbacks, no DB UUIDs in any LLM message, judgers queued but not run before the pipeline returns.
- Locations, companies and subscriptions: `tests/unit/test_locations_companies.py` (name normalization, summary output schema, ISO list), `tests/db/test_locations_companies.py` (location sync, company identity incl. alias collisions and concurrent upserts), `tests/db/test_users_feed_api.py` (users, subscriptions, feed, filters, counts, `jobs:subscriptions`), `tests/pipeline/test_entities_pipeline.py` (the summary step stores them). The fake summary LLM returns places and companies from `loc:US-CA` / `co:Name` markers in article text.
- Accounts: `tests/unit/test_security.py` (scrypt hashes incl. malformed ones and rehash, token hash, username/password policy, the attempt limiter), `tests/db/test_auth_api.py` (signup/login, legacy accounts not taken over, expired/revoked tokens, fixed expiry, ownership 403s, logout, password change, deletion with a running job, rate limits, which endpoints need a token).
- `apps/back/tests/smoke_event_api.py` (`uv run test-event-api --num N`): smoke test that POSTs random leaf keywords from the DB to a running server and prints the result. `--job` needs `TELLME_USERNAME` / `TELLME_PASSWORD`.
- `apps/back/tests/*.ipynb`, `notebook/langfuse.ipynb`: manual exploration.
- Jev experiment (`apps/back/tools/jev_experiment/`, `uv run jev-exp`): offline, never imported by the API. `export` pulls judged agent calls (agent input, DeepSeek output, gemma `overall_score`) from Langfuse into `experiments/jev/datasets/` (git-ignored); `run` asks the local Jev-Style 0.8B v3 (optional dependency group `jev`, `uv sync --group jev`; not in the API image) a Score question over the rubric's six anchor levels; `judge` re-judges a seeded, step-stratified sample with another LLM judge (reference `openai`/`gpt-6-sol` at effort none, or gemma again for its noise floor) through `llm_judger.judge_agent_output`; `report` prints agreement with gemma and with the reference judge. Every run except `--fake` is traced: rows are items of the Langfuse dataset `jev-judger/<dataset>` (linked to the original traces) and each run is a Langfuse experiment with a deterministic id (resumes join it; failed rows retry); `report` posts aggregates as experiment-level scores. The pipeline's `overall_score` scores are never written. Local records: `experiments/jev/results/<dataset>.<sample>.<run>.jsonl`. Tests: `tests/unit/test_jev_*.py` (fake backend and fake Langfuse; no jev-style needed).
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

### Jev judger experiment (2026-12-13)

Dataset `judged-2026-12-13`: 850 judged agent calls exported from Langfuse (agents `deepseek-flash`; judgers `gemma4:e4b` at temperature 1.0; grouping/keyword/summary judgers v3.0.0, resolution v3.0.0, uncertain v1.0.0). Jev = local Jev-Style 0.8B v3 (CPU, ~9.5 s per call). Reference = `openai`/`gpt-6-sol`, effort none, temperature 0, on a seeded (13), step-stratified sample of 300. Result file: `apps/back/experiments/jev/results/20261213T150439Z-judged-2026-12-13.0.8b-v3.json`; Langfuse dataset `jev-judger/judged-2026-12-13`, experiments `jev-style 0.8b-v3 | s300-seed13` and `openai-gpt-6-sol-none-t0 | s300-seed13`.

| On the 300-row sample, vs GPT-6 Sol | All | Grouping | Keywords | Resolution | Summary |
|---|---|---|---|---|---|
| Mean score: GPT / gemma | 0.757 / 0.907 | 0.544 / 0.882 | 0.811 / 0.875 | 0.857 / 0.957 | 0.815 / 0.914 |
| gemma: MAE / Spearman | 0.172 / 0.50 | 0.348 / 0.31 | 0.125 / 0.31 | 0.113 / 0.47 | 0.103 / -0.04 |
| Jev: MAE / Spearman | 0.283 / -0.16 | 0.240 / 0.08 | 0.321 / -0.25 | 0.381 / -0.17 | 0.192 / -0.14 |
| Constant (GPT's mean): MAE | 0.178 | 0.222 | 0.098 | 0.176 | 0.053 |
| Cross-entropy: Jev / constant | 1.754 / 1.414 | 1.852 / 1.587 | 1.909 / 1.087 | 1.867 / 1.092 | 1.390 / 0.793 |

Against gemma on 759 of 850 rows: Jev MAE 0.348 against the constant's 0.070, Spearman 0.12, mean expected score 0.56 against gemma's 0.91. Uncertain resolution has only 5 rows.

### Eval history

All runs replay sample `daily-2026-12-11` (44 articles) 3 times with the same models, prompt versions (plus the new `uncertain_resolution` v1.0.0 in B2) and `.env` settings (agents 0.2, judgers `gemma4:e4b` at 1.0, retries 10/30). Values are means with the range over the 3 runs. Compare any two result files with `uv run baseline compare <before> <after>`; it now prints the per-event rows too (recomputed from the runs, so old files work).

| Run | B0 | B1 | B2 | B3 |
|---|---|---|---|---|
| Commit / what changed | `8fe766a`, original pipeline | `72ebbb0`, Phases 1–4 (fixes, refactor, DB pool, concurrency, length-batched embeddings) | `a2306b5`, Phase 6 (uncertain-article step, judger fitting, grouping batches) | `e2b90fa`, uncertain-call fix + `EVENT_CONCURRENCY` 8 |
| Result file (`apps/back/baselines/results/`) | `20261211T052838Z-…` | `20261211T121122Z-…` | `20261211T135555Z-…` | `20261211T162822Z-…` |
| Latency per build (wall) | 377 s (370–386) | 97 s (95–100) | 123 s (120–128) | 128 s (121–139) |
| Grouping: event groups / uncertain articles per run | not logged | not logged | 2–5 / 10–15 | 3–14 / 4–16 |
| Resolution stage (sequential, one call per group) | – | 4.4 s | 4.4 s | 12.3 s (3.4–19.7) |
| Collect stage (search/fetch replayed, so mostly embedding) | 344 s | 79 s | 87 s | 82 s |
| Event stage (summary + keywords, wall) | 21.6 s | 8.7 s (8.2–9.6) | 23.5 s (21.6–25.7) | 22.4 s (17.4–28.2), measured |
| Events per run | 4.3 (2–8) | 3.0 (3–3) | 12.0 (11–13) | 11.7 (11–13) |
| **Latency per event** (wall / events) | 120 s | 32.3 s (31.5–33.2) | 10.3 s (9.8–11.1) | 11.0 s (10.7–11.3) |
| **Event stage per event** | 5.39 s | 2.91 s (2.72–3.18) | 1.96 s (1.94–1.97) | 1.91 s (1.58–2.17) |
| Judger: grouping | 0.930 | 0.933 | 0.920 | 0.937 |
| Judger: resolution | 0.922 | 0.902 | 0.914 | 0.974 |
| Judger: summary | 0.889 | 0.900 | 0.904 | 0.907 |
| Judger: keywords | 0.835 | 0.852 | 0.849 | 0.851 |
| Judger: uncertain resolution | – | – | 0.892 | 0.893 |
| Attempts per agent call | 1.0 | 1.0 | 1.0 | 1.0 |
| Tokens per run, summary (in / out) | 22,417 / 1,739 | 21,268 / 1,261 | 37,621 / 4,284 | 36,441 / 4,247 |
| Tokens per run, keywords (in / out) | 5,299 / 1,021 | 3,646 / 717 | 14,033 / 2,717 | 13,790 / 2,663 |
| Tokens per run, resolution (in / out) | 14,766 / 889 | 10,172 / 634 | 10,764 / 675 | 25,441 / 1,429 |
| Tokens per run, uncertain (in / out) | – | – | 8,782 / 1,020 | 5,913 / 589 |
| Failed runs / judger failures | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

Notes on comparability:
- B3's result file says `e2b90fa (dirty)`: Phase 7 files were edited while it ran; the pipeline code it imported at start was `e2b90fa`.
- Event stage before B3 is derived (wall time minus the stages that ran one after another before it); from B3 on it is measured (`process_events` stage).
- Summary judger scores are not strictly comparable between B0 and later runs: the summary input changed in Phase 1.
- Summary judger scores are not comparable across summary agent v1.0.0 / judger v3.0.0 and agent v1.1.0 / judger v3.1.0 (2026-12-12: the agent also returns locations and companies, the judger scores them). A B4 run on the same sample is needed before comparing summary scores, tokens or latency with B3; not run yet.
- B2 ran before commit `9857623`: in B2, the second uncertain-review call of a run could not see events the first one created, so B2 may count a few duplicate events (one run had three events for one Nvidia 10-Q filing).

### What the evals support (for future decisions)

- **Quality has been flat.** Every judger mean in B1 and B2 is inside B0's run-to-run range. With 3 runs and a `gemma4:e4b` judger at temperature 1.0, only differences outside the before-range (starred by `compare`) are evidence; smaller moves are noise.
- **Coverage was the real gap.** In B2 grouping marked 10–15 of 44 articles uncertain per run; before Phase 6 these were dropped silently (counts for B0/B1 were not logged, but the grouping prompt and input were the same). The uncertain step turned them into events (3 → 12 per run) at a judger score of 0.892. Event quality for the new events rests on that score and a manual look at one run; no labeled check exists.
- **Latency has a fixed part and a per-event part.** Fixed: ~90–100 s per build before the event stage, almost all CPU embedding of article text (77 s for the sample's 27 full texts); it does not grow with events. Per event: ~2 s of event-stage wall time at `EVENT_CONCURRENCY` 4 (no better at 8). Use latency per event to compare builds that find different numbers of events, and total latency for the DAG's 900 s limit.
- **Cost grows with events.** Per event, B2 spent about 3,100 input / 360 output summary tokens and 1,200 / 230 keyword tokens; the uncertain step adds about 1,100 / 130 per uncertain article.
- **Levers not taken yet:**
  - Embedding window 2,048 tokens instead of 8,192: 55 s instead of 77 s on the sample, but vectors change (minimum self-cosine 0.869), so similar-article matching changes. Needs its own eval.
  - A GPU for embedding (none on the dev machine).
  - Judger temperature 0 (code default; `.env` keeps 1.0): less score noise, but scores before and after are not comparable, so re-baseline when switching.
- **Event concurrency above 4 does not help (B3).** At 8, the event stage per event was 1.91 s against 1.96 s at 4 (inside run noise), while the summed summary-call time doubled (110 s against 56 s): DeepSeek answers each call more slowly when more run at once. The default went back to 4. Further event-stage gains need fewer or shorter calls, not more parallel ones.
- **Grouping varies a lot between runs at the same settings (B3).** One run made 3 groups and left 16 articles uncertain, the others 12–14 groups and 4 uncertain. More groups make resolution (one call per group, sequential by design) slower (up to 20 s) and costlier (resolution input 9k–36k tokens per run). Event counts end up similar (11–13) because the uncertain step catches what grouping leaves. A lower grouping temperature, or judging grouping consistency over repeated runs, would address this; not tried.
- **The uncertain-call fix is not visible in counts:** events per run 11.7 against 12.0, inside noise.
- **Not measured:** live `/v1/events:build` latency (search results vary; recording the sample's search + fetch one page at a time took ~9 min, now parallel).
