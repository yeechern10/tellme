# Plan: rebuild, optimize and improve TellMe

## Context

The owner wants (2026-12-11): cleaner code, reliability + tests, a faster daily run, lower cost / better quality, and a Gradio UI.

**API compatibility decision required before Phase 5 implementation:** `.agent/context.md` and `.agent/decisions.md` currently make the request and response shapes of `POST /v1/events:build` a hard constraint. The proposed `202 + job_id` response changes that contract; updating the Airflow DAG alone does not preserve compatibility for other callers. Before implementing Phase 5, the owner must explicitly choose one of these paths and record it in `decisions.md` / `context.md`:
- preserve the existing endpoint contract and introduce a separate asynchronous endpoint; or
- approve the breaking response change, identify all known callers, and define whether a compatibility window or API version is needed.

Until that decision is recorded, Phase 5 is design-only and implementation is gated. The other four hard constraints remain in force.

Known callers of `POST /v1/events:build` in the repo: `apps/dags/build_events_daily.py` and the smoke script `apps/back/test/test_event_api.py`. The Gradio UI (Phase 8) will be a third. **Recommended path:** keep the existing endpoint unchanged and add `POST /v1/jobs:build` + `GET /v1/jobs/{job_id}`. It needs no constraint change. The DAG and UI move to the job endpoints, and the sync endpoint stays for the smoke script and any outside caller.

## Delivery milestones

Keep the first delivery focused on a reliable, measurable backend. The later phases remain in this plan, but are separate acceptance milestones rather than one release-sized change:

1. **Reliability baseline:** Phase 0 plus the Phase 1 correctness fixes. Exit when target-behavior tests pass and the baseline has been recorded.
2. **Backend maintainability and data access:** Phase 2 and Phase 3. Exit when the characterization suite remains green and migrations work on both a fresh database and a copy of the current schema.
3. **Measured runtime improvements:** Phase 4 and Phase 6. Exit only with before/after measurements and no unexplained quality or failure-rate regression.
4. **Async API and Airflow:** Phase 5, only after the API compatibility decision and execution model are settled.
5. **Deployment and UI:** Phase 7 and Phase 8, independently releasable after the API they depend on is stable.

Each milestone should have its own reviewable change set and acceptance summary. A milestone may be split further; do not make the next milestone a prerequisite for shipping a completed earlier one unless a dependency is stated explicitly.

Exploration found the system works but is fragile and slow:
- **Crash paths:**
  - `TokenizerWrapper` has no `decode` (`app/llm/detect_event.py:316-340`, used at :437).
  - `retrieve.get_article_event` uses `event` before its None check (`app/db/retrieve.py:79`), then `existed_event_ids.update(None)` runs (`app/core/pipeline.py:76`).
  - LLM-invented refs raise `KeyError` (pipeline.py:171, 227, 237).
  - `get_conflict_condition` builds SQL from a URL string (`app/db/insert_record.py:18-29`).
  - A null `published_at` makes the response a 500.
- **Wrong results:**
  - The summary agent receives plain text instead of the JSON its prompt expects, and each content batch overwrites the summary (detect_event.py:555, 605).
  - `discarded` is never written to the DB.
  - Completed articles are re-fetched on most runs (`collect_news.py:276-279`).
  - Langfuse `score_id`s collide, so one score per trace survives.
  - Keywords are sorted ascending (`api/v1/events.py:49`).
  - The ltree cascade trigger doesn't fire on re-parent.
- **Slow:**
  - Everything is sequential inside an `async def` route, which blocks the event loop.
  - Article fetch retries 4xx responses for up to 95 s per article.
  - A new DB connection per event, with N+1 queries.
  - The HNSW index is likely bypassed (`get_similar_articles` CROSS JOIN).
  - A new LLM client per call, with no timeout and no backoff.
- **Messy:**
  - About 70 lines of the agent-call pattern are copied 4×, plus 18 `settings.*` lines copied 4× in pipeline.py.
  - Dead code: `summarize_article.py`, `response_json.py`, judger result models, `update_event_articles`, unused imports.
  - Unused deps: selenium, playwright, argon2, prometheus, sklearn, bs4, openai, dotenv; gradio is a main dep.
  - CLAUDE.md wrongly says selenium and playwright are used.

Work happens in worktree `.claude/worktrees/rebuild-optimize`, branch `worktree-rebuild-optimize`. Each phase is one or more commits that leave the app runnable.


## Phase 0: safety net (tests + lint)

- Add dev deps `pytest`, `pytest-mock`, `ruff` and `testcontainers[postgres]` (or a `docker compose` test DB) to `apps/back/pyproject.toml`. Add `[tool.ruff]` and `[tool.pytest.ini_options]`.
- Rename the `test/` package to `tests/` so it doesn't clash with stdlib `test`. Update the `test-event-api` entry point.
- **Separate baseline tests from target-behavior tests.** Baseline/characterization tests record existing behavior only to protect behavior-preserving refactors; they must not assert known bugs as desired behavior. Target-behavior tests describe the corrected contract and are added failing before the corresponding Phase 1 fix. Label the two categories clearly in test names or markers.
- **Unit tests first**, for code kept as-is:
  - `convert_relative_date`
  - `parse_single_score` (`llm/evaluation/llm_judger.py`)
  - prompt version resolution (`config.parse_prompt_version`, `_version_key`)
  - `_apply_config_fallbacks`
  - `invoke_with_retries` with a fake client
- **Pipeline characterization test.** Run `article_event_pipeline` against a pgvector test DB, with search, fetch, embedding and LLM faked at the seams (`collect_news` search/fetch, `get_llm_client`, the embedding model). Capture only behavior that is intentionally preserved through refactoring; keep expected bug fixes in target-behavior tests instead. Verify the "no database UUIDs to LLMs" constraint at the model-call boundary: assert that DB UUIDs for known fixture records are absent and that only the expected short refs are used. Do not reject arbitrary UUID-shaped text found in article content.
- **Baseline measurement gate.** Before Phase 1 changes, record a reproducible baseline on `main` using a fixed, versioned fixture/sample set and recorded model, prompt, search, and configuration versions. Record latency, tokens, retry attempts, failure rate, and available judger scores with sample counts. If a metric cannot be measured reproducibly (for example, a live search result changes), mark it unavailable and state why rather than treating a live run as a comparable baseline. Do not proceed to performance/quality claims in Phase 6 without a usable baseline or an explicitly documented limitation.
- **Replay harness (needed by the baseline gate).** Add a way to run the real pipeline with recorded search results and fetched article text, and live LLMs. One option: a `tests/fixtures/samples/<version>/` set plus a fixture-backed search/fetch implementation selected by config or a test entry point. Without this, "fixed, versioned sample set" isn't achievable, because live search changes daily. LLM output still varies, so record sample counts and treat the judger means as distributions.
- **Migration runner.** Phase 1 already adds a migration (trigger fix), so the runner belongs here, not in Phase 3. A minimal `schema_migrations` table plus `uv run migrate` applying `sql/migrations/NNN_*.sql` in order. Define the relationship between `init.sql` and the migrations: fresh DB = `init.sql` then all migrations, or `init.sql` frozen as `000_init.sql`. Test it on a fresh DB and on a dump of the current schema.
- Add a GitHub Actions workflow running `ruff check` and `pytest` (unit tests on every push; the DB test uses a service container).

## Phase 1: correctness fixes (small, test-first)

> Status 2026-12-11: done on `worktree-rebuild-optimize` (target tests in `tests/unit/test_phase1_targets.py`, `tests/db/test_db_helpers.py`, `tests/pipeline/test_pipeline_targets.py`; decisions in `decisions.md`). `init.sql` stays frozen, so its `OR REPLACE`/`IF NOT EXISTS` gaps are left as they are; migration `001` replaces the cascade trigger. Not yet measured against B0.

Each fix gets a failing test first:
- **TokenizerWrapper:** add `decode`.
- **`get_article_event`:** fix the None check. DB helpers raise instead of returning `None`; `connect_to_postgres` raises.
- **Refs from the LLM:** use `.get` lookups for refs and log/skip unknown ones (pipeline.py, `match_keyword.py:191-200`).
- **Article insert:** replace `get_conflict_condition` with `INSERT ... ON CONFLICT (link) DO UPDATE SET link = EXCLUDED.link RETURNING ...`.
- **Swallowed exceptions inside transactions:** use savepoints (`conn.transaction()` nested) instead.
- **Summary step input:** send the JSON the prompt already documents (`event{event_title,current_summary,...}`, `articles[...]`) and carry the summary forward across batches. This is a code fix, not a prompt edit. If the prompt needs changing, add `event_summary_agent/v1.1.0.txt` + a CHANGELOG entry.
- **Content-less events:** don't create a DB event with a null summary when no article has content.
- **Discarded articles:** persist `discarded` / `discarded_reason`, and save `content_status` for failed fetches.
- **Re-fetch:** fetch only when `content_status != complete`; parse Brave's `page_age` instead of relative text.
- **Langfuse score ids:** include the group/event ref in `score_id`.
- **Response building (`api/v1/events.py`):**
  - keyword sort descending;
  - None-safe `path_str`;
  - fix the always-true ternary (:41);
  - `ArticleShow` fields optional where the DB allows null.
- **SQL:** fix the ltree cascade trigger (`sql/init.sql:81-84`) with a migration file `sql/migrations/001_*.sql`; add `OR REPLACE` / `IF NOT EXISTS`.
- **Config:** fail fast at startup when the search key is missing; `serper` either implemented or rejected by validation.
- **Entity mismatch:** `Keyword.type` vs `keyword_type`.
- **NULL synonyms (found in Phase 0):** `Keyword(**row)` raises when `keywords.synonyms` is NULL; `get_event_similar_keywords` swallows it and keyword matching silently gets no candidates. Accept NULL as an empty list.

## Phase 2: structural refactor (behaviour-preserving, guarded by Phase 0 tests)

> Status 2026-12-11: done (`d92f3cf`, `47f62d1` and the RefMap/PipelineState commit). Characterization and target tests unchanged and green. Deferred: `print` calls in `migrate` and `baseline` are CLI output and stay.

- **`app/llm/agent_runner.py`.** `AgentStepConfig` is built once per step from settings by prefix (reuse the prefix list in `config._apply_config_fallbacks`). `run_agent(step, schema, user_content, background_tasks) -> (validated, attempts)` does:
  - prompt load
  - cached client
  - structured output
  - span metadata
  - `invoke_with_retries`
  - attempts score
  - judger enqueue

  `group_articles_by_event`, `event_resolution`, `event_summary` and `match_keywords_to_event` become thin input/output adapters.
- **Ref maps** become a local `RefMap` object per prompt (`app/llm/refs.py`) instead of `ref_id` attributes on shared `Article/Event/Keyword`. This keeps the no-UUID constraint and makes concurrency safe.
- **Split `pipeline.py`** into stage functions (`collect`, `load_context`, `group`, `resolve`, `summarize`, `tag`) over a `PipelineState` dataclass. Split `detect_event.py` (641 lines) by step.
- **One Langfuse client:** use `get_client()` everywhere, drop `get_langfuse_client()` constructing a new client per call, flush on shutdown.
- **Delete dead code:**
  - `llm/summarize_article.py`
  - `llm/response_json.py`
  - `*JudgerResult`
  - broken `compute_overall_score` validators
  - `update_event_articles`
  - `init_keywords_table()`
  - `check_required_keys` (replaced by validation)
  - unused imports
  - duplicate `_version_key`
- **Deps:**
  - remove selenium, playwright, argon2-cffi, prometheus-client, scikit-learn, bs4, openai, dotenv;
  - declare uvicorn / tqdm / pandas directly;
  - move gradio out of the backend.
- **Logging:** replace `print`s with the logger; fix the logger level when a handler already exists.

## Phase 3: database layer and execution model

> Status 2026-12-11: done (execution model in the decision log). Not done: batching article inserts (fetching dominates that loop). Migrations `001` and `002` not yet applied to the real database.

Before implementation, document and agree on the resource/transaction model shared by the API, pipeline, worker threads, and background judgers. Judgers use no DB today; they share only LLM clients and the Langfuse client, so their part is shutdown: flush Langfuse and let queued judger tasks finish or drop them.
- the FastAPI lifespan owns and closes the connection pool;
- each job or unit of work checks out its own connection/transaction; connections and cursors are never shared across concurrent tasks;
- define transaction boundaries for article collection and each event, and how a failed event is rolled back without discarding successful events;
- define pool sizing relative to job/fetch concurrency, shutdown behavior, and what happens to in-flight work during process shutdown/restart.

Phase 4 concurrency and Phase 5 job execution depend on this model. Do not implement those concurrency changes until the pool ownership, transaction boundaries, and worker lifecycle are settled.

- **Pooling:** use `psycopg_pool.ConnectionPool`, created in lifespan and passed through. One transaction per unit of work, no per-event `connect_to_postgres()`.
- **pgvector adapter:** register `pgvector.psycopg` so embeddings are arrays, not JSON text (`domain/entities.py:9-15`).
- **Similar-article search:** `get_similar_articles` takes the query vector as a `%s::vector` parameter so HNSW is used. Verify with `EXPLAIN`.
- **Batch the N+1 lookups:**
  - events for many articles in one query (`= ANY(%s)`);
  - keyword path labels via one join on ltree;
  - `executemany` for inserts and relationship rows.
- **Column selection:** stop selecting `content` / `embedding` where they aren't used (`db/schema.py` column lists).
- **Indexes:** add `articles(published_at)`, `articles(content_status)`, and an HNSW index on `keywords.embedding` (cheap). Delivered as a migration.
- **`init-keywords`:** idempotent (`ON CONFLICT DO UPDATE`), embeds only new or changed topics.

## Phase 4: speed

> Status 2026-12-11: done. Changed from the plan: embeddings are batched by length (the real cost was padding; truncation is a no-op at 8192 and shorter limits change vectors); event embeddings are per event inside each chain, not one batch after all summaries. Not measured against B0 yet (paid run).

Implement bounded concurrency against the Phase 3 execution model. Keep the API's current synchronous contract in this phase; do not introduce background-job semantics here.

- **Event loop:** make `build_events` a plain `def` (FastAPI runs it in the threadpool), so a running build no longer blocks `/health` and other requests. The contract is unchanged.

- **Fetching:** parallel article fetch with a `ThreadPoolExecutor`, a per-host limit and a total-time cap. Retry only on timeouts and 5xx, with backoff. 4xx and empty extraction fail immediately. Brave search runs per query in parallel, with `timeout=`.
- **Embedding:** truncate content to the model's 8k-token limit before embedding. Batch event embeddings after summaries.
- **LLM clients:**
  - cache them by `(source, model, temperature, max_tokens)`;
  - set request `timeout`;
  - SDK `max_retries=0` (the app owns retries);
  - exponential backoff with jitter in `invoke_with_retries`;
  - don't retry auth / 4xx errors;
  - lower defaults: `AGENT_MAX_RETRIES` 10→3, `JUDGER_MAX_RETRIES` 30→3.
- **Concurrency:** per-event summary→embed→keywords chains run concurrently (bounded executor, e.g. 4). Resolution stays sequential because each group sees earlier same-batch events.
- **Per-event isolation:** one failed event is logged (with the trace id) and left out of the response; it doesn't fail the whole build. There is no job result until Phase 5. Adding an `errors` field to `EventResponse` would change the response shape, so it waits for the Phase 5 decision.
- **Ollama context:** set `num_ctx` from the content budget, or cap the budget to `num_ctx`, so prompts aren't silently truncated.

## Phase 5: API job execution + DAG update (gated on the compatibility decision above)

> Status 2026-12-11: done as "job API beside the unchanged endpoint" (owner's decision, see the decision log). The DAG items (poll, email changes) are not done: the DAG keeps calling `/v1/events:build`.

- **Endpoints** (implement only the path approved in the compatibility decision above):
  - Asynchronous option: `POST /v1/events:build` keeps the same request body and returns `202 {"job_id", "status"}` only if the breaking change is explicitly approved; otherwise add a separate async submit endpoint and preserve the existing endpoint contract.
  - `GET /v1/jobs/{job_id}`: returns `{status: queued|running|succeeded|failed, error?, result?: EventResponse}`. `EventResponse` keeps its current shape, so the email code barely changes.
- **Job storage:** jobs are stored in a new `build_jobs` table (migration) so results survive a restart. The job runs in a worker thread (`run_in_threadpool` / executor), not on the event loop.
- Define duplicate-submit behavior, retention/cleanup for completed jobs, and restart recovery for jobs left `queued` or `running`. A restarted process must not leave a job permanently `running`; specify whether it is requeued, failed with a restart reason, or resumed. Define how result-persistence failures affect terminal status.
- **Judgers** still run off the critical path: after the job is marked `succeeded`, they're queued on a separate executor. The job status never waits for them, which keeps the "judgers never block the result" constraint.
- **DAG** (`apps/dags/build_events_daily.py`):
  - POST, then poll GET every 30 s up to 60 min (an Airflow sensor or a loop in the task), then email.
  - Drop the stale "returns a list" branch.
  - Add article links and keywords to the email.
- **Smoke script and docs:** update `tests/test_event_api.py` for submit+poll. Add `GET /v1/events` (list/filter) for the UI.
- **Records:**
  - `decisions.md` entry: superseding part of "Adopt the first hard constraints".
  - `context.md`: the endpoint constraint becomes "API and DAG change together"; runtime notes.
  - `CLAUDE.md`: request flow, the curl example, the fetcher list.

## Phase 6: cost and quality

> Status 2026-12-11: done in code (`24e03df` and the uncertain-step commit). Temperature defaults changed in code; the owner's `.env` still overrides them. Not measured against B0/B1 yet (paid run).

- **Judger input:** truncate or summarize `agent_input` to fit the judger's context; for the summary step, judge once per event, not per batch.
- **Skip wasted LLM calls:** no keyword-matching call when there are 0 candidates; skip groups already linked.
- **Grouping:** batch grouping input when articles exceed the context budget (the TODOs at pipeline.py:109/195).
- **Uncertain articles:** resolve them (pipeline.py:251) in a follow-up call instead of silently dropping them. Any agent prompt change goes in a new version file with a CHANGELOG entry.
- **Defaults:** code temperature defaults `1` → step-appropriate values in config (agent 0.2–0.3, judger 0). The owner's `.env` already sets agents to 0.2 (B0); judgers still run at 1.
- **Measurement:** the owner fills `context.md` baselines from a run on `main` before Phase 1 and again after Phase 6, comparing judger `overall_score`, `total_attempts`, latency and tokens in Langfuse.

## Phase 7: containers

> Status 2026-12-12: done (decision log). The app DB user is optional (`APP_DB_USER` / `APP_DB_PASSWORD`), so existing setups keep working.

- **Dockerfile:**
  - `uv sync --frozen --no-dev` at build time, not in CMD;
  - CPU-only torch index;
  - `.dockerignore`;
  - HF cache volume;
  - no `reload=True` in the container command.
- **Compose:**
  - `depends_on` Postgres with a healthcheck;
  - `POSTGRES_HOST`, `OLLAMA_BASE_URL` and Langfuse URL set for in-container networking;
  - an app DB user created by an init script.
- **Airflow:** move the hard-coded Fernet/JWT secrets out of `apps/dags/docker-compose.yml` into a `.env`.

## Phase 8: Gradio UI (`apps/web/gradio-ui`)

> Status 2026-12-12: done (decision log). All plan phases are complete.

The repository already has a Gradio scaffold (`pyproject.toml`, `uv.lock`, `README.md`, an empty `src/gradio_ui/__init__.py`). Inspect and reuse it; this phase completes the scaffold rather than creating a second UI project. Keep the UI as a separate release milestone from backend reliability/performance work.

- Its own uv project, which talks to the backend API only (no direct DB access).
- **Events tab:**
  - list/filter by date range, keyword (IPTC tree dropdown), importance;
  - detail view with summary, articles (links) and keywords.
- **Build tab:** submit `query_list` / time range, poll job status, show results.
- **Backend endpoints needed:** `GET /v1/events`, `GET /v1/events/{id}`, `GET /v1/keywords` (Phase 5 adds the first; add the rest here).
- Run with `uv run gradio-ui`; document in CLAUDE.md.

## Critical files

- `apps/back/app/core/pipeline.py`, `app/llm/detect_event.py`, `app/llm/match_keyword.py`, `app/llm/invoke.py`, `app/llm/evaluation/llm_judger.py`, `app/packages/get_llm_client.py`
- `apps/back/app/packages/collect_news.py`, `app/db/{connect_db,insert_record,update_record,retrieve,schema}.py`, `sql/init.sql` + new `sql/migrations/`
- `apps/back/app/api/v1/events.py`, `app/schemas/{request,response}.py`, `app/main.py`, `app/core/config.py`
- `apps/back/pyproject.toml`, `docker/Dockerfile`, compose files
- `apps/dags/build_events_daily.py`
- `apps/web/gradio-ui/*` (new)
- `CLAUDE.md`, `.agent/context.md`, `.agent/decisions.md`

## Verification

- **Every phase:** `uv run ruff check` and `uv run pytest` pass. The pipeline characterization test (fakes and the test DB) still passes, or its expected output is updated deliberately, with the reason in the commit.
- **Constraint tests stay green:**
  - no UUID in any LLM message;
  - unchanged prompt files (a test hashes existing `v*.txt` files against git);
  - the job reports `succeeded` before judgers finish (the fake judger sleeps).
- **Phase 3:** run `EXPLAIN ANALYZE` on the similar-articles query and confirm it uses the HNSW index scan.
- **Phase 4–5 end-to-end:**
  - `docker compose up -d`, `uv run init-keywords`, `uv run tellme`;
  - submit one build with one query and `pd`, poll `GET /v1/jobs/{id}` to `succeeded`;
  - check Langfuse for distinct per-event scores.
- **DAG:** trigger `build_events_daily` manually in the Airflow UI and confirm the email arrives with links and keywords.
- **UI:** run `uv run gradio-ui`, browse the events from that run, and submit a build from the UI.
- **Before/after numbers** (latency, judger means, attempts) go into the `context.md` baselines, measured by the owner, not estimated.
