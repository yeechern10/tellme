# Decision log

Append new entries at the bottom. Don't rewrite old entries; if a decision is reversed, add a new entry that names the one it supersedes.

Entry format:

```
## YYYY-MM-DD: <short title>

- **Context:** what prompted the decision
- **Decision:** what was chosen
- **Alternatives:** what was considered and why it was not chosen
- **Consequences:** what this changes or constrains
```

---

## 2026-12-11: Keep agent context in `.agent/`

- **Context:** Claude Code sessions need stable project facts, a record of decisions and the product requirements, without packing all of it into `CLAUDE.md`.
- **Decision:** `CLAUDE.md` holds commands and architecture and imports `.agent/context.md` (stack, constraints, runtime, testing, baselines), `.agent/decisions.md` (this log) and `.agent/PRD.md`. Saved plans go in `.agent/plans/`.
- **Alternatives:** a single large `CLAUDE.md`, which mixes stable facts with changing ones and grows without limit.
- **Consequences:** each fact lives in one file. Architecture changes update `CLAUDE.md`; stack, runtime or testing changes update `context.md`.

## 2026-12-11: Adopt the first hard constraints

- **Context:** `.agent/context.md` listed five candidate constraints seen in the code.
- **Decision:** the owner adopted all five as hard constraints: no UUIDs sent to LLMs (short refs only); existing prompt version files are never edited; judger scoring never blocks the `/v1/events:build` response; the endpoint's request and response shapes stay compatible with the Airflow DAG; settings load from `apps/back/.env` with per-step model settings falling back to the global `AGENT_*` / `JUDGER_*`.
- **Alternatives:** adopting only some of them, or leaving the list empty.
- **Consequences:** Claude stops and asks before any change that would break one of these.

## 2026-12-11: Test strategy for the rebuild

- **Context:** the rebuild plan (`.agent/plans/2026-12-11-rebuild-optimize.md`) refactors most of the backend, which had no tests.
- **Decision:** pytest with three layers. `tests/unit` needs no network or DB. `tests/db` and `tests/pipeline` use a fresh pgvector database per test (testcontainers, same image as production). The pipeline runs for real with search, fetch, embeddings, tokenizer and LLMs faked at the seams it imports; the fake LLM answers from the real prompt input. Tests are labelled `characterization` (current behaviour to preserve, never a known bug) or `target` (corrected behaviour, written failing before the fix). Hard constraints get guard tests (prompt-file hash manifest, settings fallbacks, no DB UUIDs in LLM messages, judgers only queued). Ruff starts on a narrow rule set (`E4,E7,E9,F,B`).
- **Alternatives:** mocking the DB layer (misses the SQL and pgvector behaviour where most bugs live); a shared docker-compose test DB (state leaks between tests); recorded LLM cassettes (break whenever a prompt or input format changes).
- **Consequences:** DB and pipeline tests need Docker; without it they skip. Adding a prompt version means adding its hash to `tests/unit/prompt_hashes.json`. The fakes patch module-level names, so moving those imports in a refactor means updating the tests that patch them.

## 2026-12-11: Versioned SQL migrations on top of a frozen init.sql

- **Context:** schema fixes (ltree cascade trigger, new indexes, a jobs table) must reach the existing database, which was built once from `init.sql`.
- **Decision:** `init.sql` stays the frozen base schema. Changes are `sql/migrations/NNN_*.sql`, applied once each in name order by `uv run migrate` (`app/db/migrate.py`), each in its own transaction, recorded in `schema_migrations`. A fresh database is `init.sql` + all migrations; tests build databases the same way.
- **Alternatives:** editing `init.sql` (never reaches existing databases); Alembic (adds SQLAlchemy only for migrations, which the code does not otherwise use).
- **Consequences:** `uv run migrate` is part of first-run setup and of every deploy that adds a migration. Applied migrations are never edited.

## 2026-12-11: Baseline measurements by replaying a recorded sample

- **Context:** the plan requires a reproducible baseline before Phase 1, but live search results change daily, so two live runs are not comparable.
- **Decision:** `uv run baseline record` saves one search + fetch result set (absolute dates, full article text). `uv run baseline run` replays it through the real pipeline with live LLMs, the real embedding model and Langfuse, into a `tellme_baseline` database rebuilt before every run (init.sql + migrations + keywords copied from the main DB). It records latency per stage, tokens and attempts per agent step, failures and judger scores over N runs. Samples are git-ignored because they hold third-party article text; result files (metrics only) are committed and cite the sample's sha256.
- **Alternatives:** live runs on the daily DAG request (not reproducible); committing samples (redistributes article text).
- **Consequences:** a baseline is comparable only to runs on the same sample, which must be kept locally. LLM output still varies, so results are distributions. The harness patches module-level names in the pipeline, so Phase 2 refactors must keep it working (it has its own test).

## 2026-12-11: Phase 1 correctness fixes: error handling and data-flow choices

- **Context:** Phase 1 of the rebuild plan fixed the crash paths and wrong results found in review, each test-first (`tests/unit/test_phase1_targets.py`, `tests/db/test_db_helpers.py`, `tests/pipeline/test_pipeline_targets.py`).
- **Decision:**
  - DB helpers raise on DB errors (`connect_to_postgres`, the retrieve helpers) instead of logging and returning `None`; a build that hits one fails with the real error.
  - Insert helpers are upserts (`ON CONFLICT ... RETURNING`, `xmax = 0` tells inserted from existing) inside `connection.transaction()`, a savepoint inside the caller's transaction. This replaces building SQL from the unique-violation message.
  - Refs an LLM invents (unknown `A_n`, `E_n`, `K_n`) are logged and skipped.
  - The summary agent gets the JSON its v1.0.0 prompt documents; each batch carries the previous batch's summary as `current_summary`. No prompt file changed.
  - An event whose articles have neither text nor snippet is not stored; an existing event still gets the article links.
  - Articles already fetched (`content_status = completed`) are not re-fetched; their stored text and embedding are reused. Brave's absolute `page_age` is preferred over the relative `age`.
  - `SEARCH_API` accepts only `brave` until another search is implemented; startup fails listing any missing API key.
  - `ArticleShow.snippet`, `published_at` and `source` became optional (the DB allows null; a null used to make the whole response a 500). The DAG reads only event-level fields, so this is compatible with it.
  - Re-parenting a keyword now moves its descendants (migration `001`).
- **Alternatives:** keep returning `None` and check it at every call site (the cause of the original crashes); a new summary prompt version (not needed, the prompt already documents the JSON).
- **Consequences:** behaviour that changed is listed in the target tests. Agent inputs for the summary step differ from B0 (JSON instead of plain text), and existing events now receive their current summary, so B0 judger scores for summaries are not directly comparable after Phase 1. The real database needs `uv run migrate` for migration `001`.

## 2026-12-11: Phase 2 structure: agent runner, step modules, pipeline state and ref maps

- **Context:** the agent call pattern was copied four times (about 70 lines each, plus 16 settings arguments per call), `detect_event.py` held three steps and the tokenizer, and refs were attributes on shared domain objects.
- **Decision:**
  - `llm/agent_runner.py` holds the agent call pattern (`run_agent`) and the per-step settings (`AgentStep`, `PipelineSteps.from_settings`).
  - One module per step: `grouping.py`, `resolution.py`, `summary.py`, `match_keyword.py`; plus `tokenizer.py`.
  - The pipeline is a sequence of stage functions over a `PipelineState`.
  - Refs live in `RefMap`s owned by the run (articles, events) or by one prompt (keywords).
  - Judger scores carry the same `score_ref` as attempt scores, so every agent call keeps its own Langfuse scores.
  - The baseline harness reads the judger name from score metadata.
- **Alternatives:** a class per step (more structure than four small functions need); keeping refs on entities (two events or runs sharing a keyword object could overwrite each other's refs, which blocks the Phase 4 concurrency).
- **Consequences:** tests and the baseline harness patch `app.llm.agent_runner` (`get_llm_client`, `get_client`, `get_structured_output_client`, `invoke_with_retries`). Agent inputs are unchanged, apart from attempt and judger score ids now carrying a ref.

## 2026-12-11: Phase 3 execution model: one pool, one connection per unit of work

- **Context:** every helper opened its own connection (`connect_to_postgres()` per event and per lookup), embeddings came back as text to parse, the similar-article search could not use the HNSW index, and lookups ran one query per row. Phase 4 adds concurrency, which needs a settled model first (plan, Phase 3).
- **Decision:**
  - The FastAPI lifespan opens one `psycopg_pool.ConnectionPool` (`DB_POOL_MAX_SIZE`, default 4: one build uses one connection at a time; Phase 4 sizes it to event concurrency + 2) and closes it on shutdown, which waits for checked-out connections. The pipeline takes it as `db`; without one it uses `DirectDatabase`, a fresh connection per unit of work (CLI tools, baseline harness, tests).
  - Units of work, each on its own connection and transaction: storing the collected articles; loading context (read-only); marking discarded articles; each event's summary write; each event's keyword write. A failed event rolls back only its own writes; events already stored stay. Connections and cursors are never shared between threads.
  - Shutdown: uvicorn stops taking requests, then the lifespan closes the pool and flushes Langfuse. A build still running when the process is killed loses only its uncommitted unit; judgers still queued are dropped (as before).
  - The pgvector adapter is registered on every connection. Similar-article and keyword searches pass the query vector as a parameter, so `ORDER BY embedding <=> %s` can use the HNSW index (checked with EXPLAIN in a test).
  - Event and keyword lookups are batched; keyword paths come from one ltree subquery; article text and embeddings are not loaded for context-only articles.
  - Migration `002` adds an HNSW index on `keywords.embedding` and btree indexes on `articles(published_at)` and `articles(content_status)`.
  - `init-keywords` is a sync: it embeds only new topics or topics whose embedding text changed, and writes only rows that differ.
- **Alternatives:** an async driver and pool (the pipeline and LLM calls are synchronous; Phase 4 uses threads); one transaction for the whole build (one failed event would undo every other event); batching article inserts (one round-trip per article inside the fetch loop; fetching dominates that stage).
- **Consequences:** the real database needs `uv run migrate` for migrations `001` and `002`. Code that writes to the DB takes a `db` (or a connection) instead of opening its own. Article vectors in memory may be `pgvector.Vector`, numpy arrays, lists or text; `Embedding` parsing accepts all of them.

## 2026-12-11: Phase 4 speed: bounded concurrency, length-batched embeddings, app-owned retries

- **Context:** a build ran every fetch, search, event summary and keyword match one after another; the endpoint was `async def` around blocking code, so a build blocked `/health`; LLM clients were rebuilt per call with no timeout and two retry layers (SDK and app, up to 10 and 30 attempts). In the replayed B0 sample, the 344 s collect stage was almost all embedding: batches of 16 padded to the longest text (one 8k-token article made its whole batch cost 8k tokens each).
- **Decision:**
  - `build_events` is a plain `def` (FastAPI threadpool). Request and response unchanged.
  - Search queries run in parallel; pages are fetched by a thread pool (`FETCH_CONCURRENCY`, `FETCH_PER_HOST`, `FETCH_TOTAL_TIMEOUT_SECONDS`), each thread with its own scraper session, no DB connection held while fetching. Only timeouts, connection errors, 429 and 5xx are retried, with jittered backoff; other 4xx, extraction errors and empty pages fail at once.
  - Embeddings are batched by length under a padded-token budget (`EMBED_BATCH_TOKENS` 8192). On the B0 sample: 345 s → 77 s, identical vectors (min cosine 1.000000). Truncating input instead (`max_seq_length` 2048: 55 s, min self-cosine 0.869) was measured and not adopted: it changes the vectors.
  - Summary + keywords run as one chain per event, `EVENT_CONCURRENCY` (4) at a time, each in a copied context (Langfuse trace). A failing event is logged with the trace id and left out of the response; its own writes roll back. Grouping and resolution stay sequential.
  - Shared tokenizer and embedding model are used behind locks.
  - LLM clients are cached by settings, with `LLM_TIMEOUT_SECONDS` and SDK `max_retries=0`; `invoke_with_retries` backs off with full jitter and does not retry 4xx (except 408/429). Defaults `AGENT_MAX_RETRIES` 10→3, `JUDGER_MAX_RETRIES` 30→3 (B0 needed 1 attempt per call).
  - Ollama clients use `OLLAMA_NUM_CTX`; the summary input budget is capped to it, so prompts are split instead of silently cut.
- **Alternatives:** async rewrite (the stack is synchronous; threads suffice for I/O-bound work); embedding events in one batch after all summaries (the keyword step of each chain needs its event's embedding); reporting failed events in the response (changes the response shape; waits for the Phase 5 decision).
- **Consequences:** a build can return fewer events than before when an event fails, instead of failing with a 500. The baseline harness's summary and keyword stage times are summed thread time. Up to `EVENT_CONCURRENCY` agent calls (and their queued judgers) hit the LLM providers at once.

## 2026-12-11: Phase 5: job API beside the synchronous endpoint

- **Context:** a build holds one HTTP request open for minutes. A dropped connection loses the result while the build goes on, an Airflow retry starts a second paid build, a restart loses the work, and the response has no place to report events that failed. The planned Gradio UI cannot hold a request open for minutes. The plan required the owner to choose between changing `POST /v1/events:build` to return a job id (and updating the DAG) or adding a job API beside it.
- **Decision:** the owner chose to keep `POST /v1/events:build` unchanged (the DAG is not modified) and add:
  - `POST /v1/jobs` (same `EventRequest`) → `202 {job_id, status}`; `GET /v1/jobs/{job_id}` → status, timestamps, `error`, `failed_events`, `result` (`EventResponse`); `GET /v1/events?limit=&since=` for the UI.
  - Jobs are rows in `build_jobs` (migration `003`). A partial unique index allows one active (queued or running) job per request hash: a duplicate submit returns the active job with `200`. A finished request can be submitted again (the news changes).
  - Jobs run on their own executor, `JOB_WORKERS` (1) at a time, so they don't compete with each other for LLM rate limits; the synchronous endpoint is separate.
  - Terminal status: `succeeded` is written together with the result; if the build raises, or the result cannot be stored, the job is `failed` with the reason. If even that write fails, the row stays `running` until the next startup.
  - Restart: at startup, jobs left `queued` or `running` are marked `failed` ("interrupted ... submit it again"), not re-run (a re-run is a new paid build over different news). Finished jobs older than `JOB_RETENTION_DAYS` (30) are deleted at startup.
  - Judgers of a job are queued only after it is `succeeded`, on a separate single-thread executor (the "judgers never block the result" constraint). A failed job queues none, as the synchronous endpoint does.
  - The API refuses to start while a migration is pending, so a missing `build_jobs` table is reported plainly.
- **Alternatives:** changing `/v1/events:build` to `202 + job_id` and making the DAG poll (breaks a hard constraint; not needed now that a replayed build takes ~100 s); re-running interrupted jobs at startup (unexpected paid builds); a task queue such as Celery or Arq (a broker and a worker process for one daily build and a small UI).
- **Consequences:** the hard constraint on `/v1/events:build` stands unchanged. Deploying this needs `uv run migrate` (migration `003`). A job that dies with the process is reported as failed only after the next startup. Jobs and the synchronous endpoint share the DB pool; with both running at once, event chains may wait briefly for a connection.

## 2026-12-11: Phase 6: cost and quality changes, and a step for uncertain articles

- **Context:** Phase 6 of the rebuild plan. Judgers (Ollama, 16k context) could silently receive input longer than their context; a summary written over several batches was judged once per batch; keyword matching called the LLM with no candidates; grouping sent every article in one call whatever its size; articles grouping or resolution marked uncertain were dropped, although the resolution prompt says they go "for full-text review by another agent"; code temperature defaults were 1.
- **Decision:**
  - Judgers: when the message would not fit the judger's context (estimated at 3 characters per token), the middle of the agent input is replaced by a marker; the agent output is never cut, and if it alone does not fit, the call is not judged (logged).
  - Summary: judged once per event, on the final batch, which carries the summary of the earlier batches.
  - Keyword matching: no call when an event has no candidates.
  - Grouping: split into batches that fit the agent's context, at most 100 articles each (the answer lists every article), ordered by publication time; group refs get a batch prefix. With DeepSeek's window, the DAG's daily input stays one call. An event split across batches is joined again in resolution through the same-batch events.
  - New step `uncertain_resolution` (agent and judger prompts `v1.0.0`, new files; schema `UncertainResolutionAgentResult`): after resolution, the remaining uncertain articles are reviewed with up to 4,000 characters of their text, 8 per call, against the run's events and their similar articles' events. Results: match, new event, non-event (stored as discarded with the reason), or still uncertain (left out, counted in the log). `UNCERTAIN_RESOLUTION_ENABLED` turns it off. Settings fall back to the global `AGENT_*` / `JUDGER_*` like every step; the step list is `Settings.STEP_PREFIXES`.
  - Code defaults: `AGENT_TEMPERATURE` 0.2, `JUDGER_TEMPERATURE` 0. The owner's `.env` overrides them (judgers at 1.0), and the retry limits (10 and 30); changing `.env` is left to the owner.
- **Alternatives:** sending uncertain articles back through the resolution prompt (it works from titles and snippets only, which is why they were uncertain); full article text for uncertain articles (the beginning identifies the occurrence; full text multiplies cost); judging every summary batch (each judgement sees only part of the event).
- **Consequences:** a run with uncertain articles makes one more agent call per 8 such articles, plus its judger, and can return more events than before. Judger scores for summaries now cover one call per event, so `n` drops for multi-batch events. Baseline compare shows the new step as its own row.

## 2026-12-12: Compare builds per event; event concurrency 4 → 8

- **Context:** B2 found 12 events per run instead of 3 and took 123 s instead of 97 s. Total latency alone made the build look slower although each event got cheaper; the owner asked for a per-event measure and less latency growth from more events.
- **Decision:**
  - The baseline harness times the event stage as a whole (`process_events`, wall time) and reports latency per event, event-stage wall time and event-stage time per event; `compare` recomputes them from the runs, so older result files compare too (event stage derived as wall time minus the earlier sequential stages).
  - `EVENT_CONCURRENCY` default 4 → 8, `DB_POOL_MAX_SIZE` 6 → 10. The event stage waits on the LLM API (summary ~5 s, keywords ~2 s per event in B2), so twice the concurrency should roughly halve it for ~12 events without more CPU.
  - The eval history and what it supports are kept in `.agent/context.md` ("Eval history", "What the evals support").
- **Alternatives:** starting summaries before resolution finishes (later groups and the uncertain step can still add articles to an event, which would mean summarizing it twice); a shorter embedding window to cut the fixed ~80 s (changes similarity results; needs its own eval).
- **Consequences:** up to 8 summary or keyword calls hit DeepSeek at once; queued judgers likewise reach Ollama sooner. Not yet measured (B3).

## 2026-12-12: Phase 7 containers

- **Context:** the API container ran `uv sync` at every start (slow, needs network, could drift from the image), installed PyPI's Linux torch with ~3 GB of CUDA libraries the CPU-only host never uses, ran as root, re-downloaded models per container, and reached Postgres, Ollama and Langfuse through `localhost` settings meant for the host. The Airflow compose file carried a real Fernet key and API secrets as defaults in git.
- **Decision:**
  - Multi-stage image: `uv sync --frozen --no-dev` at build time (dependencies in their own cached layer), runtime on `python:3.13-slim` as user `tellme`, `uvicorn` with one worker and no reload, healthcheck on `/health`, `HF_HOME` on a named volume.
  - torch is a direct dependency so `[tool.uv.sources]` can take it from the PyTorch CPU index on Linux only (Windows/macOS PyPI wheels are CPU builds); the lock drops the CUDA and Triton packages.
  - Compose keeps `apps/back/.env` as the single settings source and overrides only container networking (`POSTGRES_HOST=postgres`, `OLLAMA_HOST` and `LANGFUSE_BASE_URL` via `host.docker.internal`, with `host-gateway` for Linux). The API waits for Postgres's healthcheck.
  - An optional API database user (`APP_DB_USER` + `APP_DB_PASSWORD`) with row privileges only, plus default privileges for tables migrations create later; created by an init script on a new volume, or by running `sql/roles/app_user.sql` by hand. Without those two settings nothing changes: the API uses the `.env` user. Schema work runs as the admin user (`docker compose run --rm admin migrate`); the API's startup migration check is read-only for that reason.
  - Airflow's Fernet key, JWT secret and API secret key moved to the git-ignored `apps/dags/.env`; compose fails with a message when one is missing. The local `.env` keeps the current values so stored connections stay decryptable.
- **Alternatives:** migrating automatically at container start (schema changes would ride along with any restart, as the admin user); making the API user mandatory (breaks the existing database and `.env` until the owner creates it).
- **Consequences:** the old secrets remain in git history: rotate them (Fernet rotation needs `airflow rotate-fernet-key`). `apps/dags/.env` exists only in the checkout where it was created; the main checkout needs a copy before its Airflow starts again. Rebuild the API image (`docker compose build`) to pick up dependency changes.

## 2026-12-12: Event concurrency back to 4 (supersedes the 4 → 8 part of "Compare builds per event")

- **Context:** B3 measured `EVENT_CONCURRENCY` 8 against B2's 4 on the same sample.
- **Decision:** default back to 4, `DB_POOL_MAX_SIZE` back to 6.
- **Alternatives:** keep 8 (no measured gain: event stage 1.91 s per event against 1.96 s, inside noise; summed summary-call time doubled, so DeepSeek serves concurrent calls more slowly rather than faster).
- **Consequences:** half the concurrent load on DeepSeek and on the Ollama judgers for the same latency. The per-event metrics stay in the harness.

## 2026-12-12: Phase 8 Gradio UI and its read endpoints

- **Context:** the plan's last phase: a UI to browse stored events and start builds, in the existing `apps/web/gradio-ui` scaffold, talking to the API only.
- **Decision:**
  - Backend: `GET /v1/events` gains `until`, `keyword`, `min_importance` and `offset`; new `GET /v1/events/{id}` and `GET /v1/keywords`. Keywords are identified by their IPTC `source_id` (the ltree path is built from database UUIDs and means nothing to a person). The keyword filter includes the keywords below the chosen one, and `/v1/keywords` counts events the same way, so a count equals what the filter returns.
  - Stored events are returned as `StoredEventShow` = `EventShow` + `id`. The build response (`EventShow`, the DAG's contract) is unchanged; job results keep that shape too.
  - Stored events list their articles oldest first (was: by UUID).
  - UI: Gradio Blocks with an Events tab (filters, paged table, detail on row select) and a Build tab (job submit, `gr.Timer` polling every 3 s, stops when the job finishes). HTTP is in `client.py`, formatting in pure functions in `views.py`; tests fake the API with httpx `MockTransport`. The Build tab warns that a build is paid.
  - Checked against the real database (1,313 events): each read endpoint answers in under 50 ms; list and detail render in the browser.
- **Alternatives:** an `id` field on the build response (compatible for the DAG, but the hard constraint is cheaper to keep untouched); filtering by keyword UUID (meaningless in URLs and logs); the UI reading Postgres directly (the plan requires API-only).
- **Consequences:** no authentication: the UI and API are meant for localhost. Anyone who can reach the UI can start paid builds.

## 2026-12-12: Locations, companies and user subscriptions

- **Context:** events carried only IPTC keywords, and `users` / `user_keywords` existed in `init.sql` without any API, so nobody could record an interest. The owner wants to push events to users later by interest, by place (country or state) and by followed companies (e.g. Anthropic, Nvidia). Plan: `.agent/plans/2026-12-12-locations-companies-subscriptions.md`.
- **Decision:**
  - Extraction is part of the summary step, not a new step (owner's choice): summary agent prompt `v1.1.0` also returns the event's complete `locations` and `companies` lists, and summary judger `v3.1.0` scores them. Each batch sees the previous batch's lists; the final batch's lists replace the stored ones. An answer without the fields (prompt `v1.0.0`) leaves stored entities alone.
  - Locations are ISO 3166-1 countries and ISO 3166-2 subdivisions, loaded from `pycountry` by `uv run init-locations`. Nested subdivisions are flattened so every subdivision's parent is its country. The LLM sees ISO codes, never UUIDs. An unknown subdivision falls back to its country; an unknown country is dropped and logged.
  - Companies are an open list. Identity is `normalize_company_name` (case, accents, punctuation, trailing legal suffixes) on the name, then a unique alias match. An alias already owned by another company (as a name or alias) is skipped and logged; several companies sharing an alias raise `LookupError` instead of picking one. A ticker is set only when empty. Company writes take a transaction-level advisory lock, so concurrent event chains cannot create duplicates or share an alias.
  - Entities appear only on stored-event shapes (`GET /v1/events`, `/v1/events/{id}`, the feed). `POST /v1/events:build` and job results keep `EventShow` unchanged.
  - Filters and counts: `location` (a country includes its subdivisions, a subdivision only itself) and `company` (name or alias) on `GET /v1/events`; an unknown value is a 422 and a known one with no events an empty list. `GET /v1/locations` and `/v1/companies` count distinct listable events, so each count equals what the filter returns.
  - Users API with keyword, location and company subscriptions. A company can be followed before any event names it. Unknown user is 404; an unknown keyword, location or non-country `country_code` is 422. `users.country_code` is profile data and does not imply a location subscription.
  - Feed `GET /v1/users/{id}/feed`: events matching any subscription, each with `matched_by` (one entry per matching subscription, sorted by type then label). Pushing is not built. `user_event_interactions` has one row per user and event, so a push job can deliver at most once per event and use that row to dedupe; repeated sends would need a send-history table.
  - `POST /v1/jobs:subscriptions` builds the query list from followed companies (name) and locations (`<subdivision>, <country>` or the country), most-followed first, deduplicated, capped by `SUBSCRIPTION_MAX_QUERIES` (1–20, `EventRequest`'s limit), and submits a normal job. `EventRequest` and the DAG are unchanged.
  - No authentication, so the API binds to loopback only: standalone `127.0.0.1`, compose `127.0.0.1:8000:8000`.
- **Alternatives:** a separate entity-extraction step (one more call per event; rejected by the owner in favour of no extra call); locations as `keywords` rows with `keyword_type = 'location'` (would mix into the IPTC embedding candidates of keyword matching); cities (GeoNames: far larger table, ambiguous names); a seeded company list only (misses private companies such as Anthropic); entities on the build response (additive, but the DAG contract is cheaper to keep untouched, as for `id`); a send-history table now (no push job yet).
- **Consequences:** deploy needs `uv run migrate` (migration `004`) and `uv run init-locations`. Summary judger scores are not comparable with B0–B3 (new agent and judger versions), and summary output tokens grow; a B4 baseline is needed. The 1,313 existing events get locations and companies only when a later build adds articles to them (no backfill: it would re-run paid summaries). Two spellings the normalizer does not join stay separate companies until an alias links them. The API is unreachable from other hosts until authentication is added; on a Linux Docker host the DAG cannot reach a loopback-bound standalone API.

## 2026-12-12: User accounts: password login, session tokens, scope of auth

- **Context:** users, subscriptions and the feed existed without any login, so any caller could read or change any user and start paid builds. The owner asked for sign up and log in in the API and the Gradio UI. Plan: `.agent/plans/2026-12-12-user-auth.md`.
- **Decision:**
  - Scope (owner's choice): `/v1/users/...` needs a session for the same user id (403 for any other id, existing or not; identity is the id, never the username), and paid job submits (`POST /v1/jobs`, `/v1/jobs:subscriptions`) need a session. `POST /v1/events:build` (DAG contract, hard constraint), `GET /v1/jobs/{id}` and the read endpoints stay open. `POST /v1/users` is replaced by `POST /v1/auth/signup`.
  - Sessions (owner's choice): opaque random bearer tokens; the `sessions` table (already in `init.sql`, created by migration `005` where missing) stores only the sha256. Expiry is fixed at issue (`SESSION_TTL_DAYS` 30); `last_used_at` is diagnostic. Logout is idempotent. A password change logs out every other session of the user; deleting a user deletes its sessions (cascade).
  - Passwords: stdlib `hashlib.scrypt` (n=2^14, r=8, p=1), parameters stored with the hash, rehashed on login when weaker; malformed or over-costly stored hashes verify as false. 8–128 characters, checked before hashing. Unknown names, accounts without a password and wrong passwords get the same 401 after the same work (a dummy hash). A wrong current password on password change is 403, so 401 always means "no valid session".
  - Failed logins are limited in memory per account and per client IP (sliding window, bounded key count); signups count against the IP. The API runs one process, so in-memory is effective; more processes would need a shared store.
  - Usernames are trimmed and lower-cased, 3–32 of `a-z0-9._-`, some names reserved (admin, root, system, tellme, ...), unique case-insensitively (index on `lower(username)`).
  - Existing users keep `password_hash` NULL: they cannot log in and keep their subscriptions; signing up with their name is a 409. Recovery is an operator action: delete the abandoned row, or set a hash out of band (`app.core.security.hash_password` in a Python shell, then `UPDATE users SET password_hash = ...`).
  - `build_jobs.user_id` records the submitter for audit only (`ON DELETE SET NULL`); a running job of a deleted user finishes without an owner. Deduplication stays per request, across users.
  - `POST /v1/jobs:subscriptions` now searches the caller's own follows (companies first, then locations, by text) instead of every user's follows.
  - UI: the session is kept in `gr.BrowserState` (encrypted with `TELLME_UI_SECRET`, random per process when unset), confirmed with `GET /v1/auth/me` before account controls show, dropped on logout and on any 401. Assumes a trusted, single-user browser profile.
- **Alternatives:** JWT (no revocation before expiry; adds a dependency and a secret); auth on every endpoint (breaks the DAG contract or needs a service credential, and the read endpoints are free); argon2/bcrypt packages (a new dependency for no gain at this scale); sliding expiry (a stolen token would never expire while used); server-side UI sessions (more state for a local, single-user UI).
- **Consequences:** deploy needs `uv run migrate` (migration `005`). Clients of `POST /v1/users`, `/v1/users/...` or job submits must log in first; the Airflow DAG is unaffected. `uv run test-event-api --job` needs `TELLME_USERNAME` / `TELLME_PASSWORD`. The two pre-existing users in the dev database cannot log in until an operator sets their credentials or deletes them. The API is still meant for loopback only.

## 2026-12-13: Jev experiment design (judgers first)

- **Context:** the owner wants to know whether a Jev decision model (state + question + options in, a calibrated probability per option out) could replace the gemma judgers and some agents, measured before any switch. Plan: `.agent/plans/2026-12-13-jev-experiment.md`; this round covers the judgers only.
- **Decision:**
  - Model: the local open-weights Jev-Style 0.8B v3 through the `jev-style` package (CPU, 25,600-token input), in an optional dependency group `jev`. Not the hosted TypeSafe Jev (paid) and not Ollama (Jev is not in its library; the GGUF builds need llama.cpp and their own scorer).
  - Labels from Langfuse, not new paid calls: `uv run jev-exp export` matches each gemma `overall_score` to the agent call it judged. The LangChain generations sit beside the `invoke_with_retries` span under the step span, so a call's generations are those inside its time window, the `total_attempts`-th is the successful one, and its output must validate against the step schema; multi-call spans use the batch number in the score ref. Rows that don't match uniquely are skipped and counted.
  - Judger question: a Jev Score over the six levels 0.0–1.0 that every audited judger rubric defines in its "Overall Score" section, each level described by that rubric's own anchor text (`tools/jev_experiment/anchors.py`). The state is the rubric, the agent input (middle cut by `fit_agent_input` when long) and the agent output; a UUID in the state is refused.
  - gemma's score becomes a soft target split between its two nearest levels (0.9 → half 0.8, half 1.0) instead of being rounded: 0.9 is gemma's most common score and lies exactly between two anchors, and the split keeps the raw score as the expected value.
  - References: a constant baseline (the dataset mean, fitted on the same rows) and gemma re-judging a seeded, step-stratified sample of 200 calls. The rerun goes through `score_agent_output` with fail-closed Langfuse stubs, because score ids are deterministic and posting would overwrite the original scores.
  - Results are reported as agreement with gemma, not accuracy.
- **Alternatives:** fixed 11 classes for grouping (group labels are arbitrary between answers; grouping is deferred, see the plan); rounding gemma scores to the nearest level (arbitrary for 0.9); shadowing live calls (spends money and touches production code); replaying the baseline sample (few calls per paid run).
- **Consequences:** no pipeline, prompt, API or DAG change; the API image is unchanged (`uv export --no-dev` has no jev-style). Datasets stay local because they hold article text; result files hold metrics and per-row probabilities with Langfuse ids only.


## 2026-12-13: Jev experiment: GPT-6 Sol as reference judge, every run traced in Langfuse

- **Context:** on 759 of 850 exported calls, Jev-Style 0.8B v3 agreed with gemma worse than a constant guess (MAE 0.348 against the constant's 0.070, cross-entropy 1.730 against 0.868, Spearman 0.12). But gemma4:e4b at temperature 1.0 is itself a weak label: scores bunch near 0.9 (mean 0.904), so a constant wins almost by construction. DeepSeek-flash as reference would grade its own outputs. The owner also wants every experiment or eval traceable.
- **Decision:**
  - Reference judge: `openai`/`gpt-6-sol`, reasoning effort none, temperature 0, same rubric (the row's judger prompt version), input fitting and score parsing as the background judgers, on a seeded (13), step-stratified sample of 300 rows (estimated ~$3). The report compares Jev and gemma with it.
  - `llm_judger.judge_agent_output` is split out of `score_agent_output` (which still posts the same `overall_score` with the same id) so the experiment reuses the judger path without posting.
  - Every `jev-exp` run except `--fake` is traced: a Langfuse dataset `jev-judger/<dataset>` with one item per row (deterministic ids, linked to the source trace and generation), each run a Langfuse experiment with a deterministic id from dataset and run name (an interrupted run resumes into it; rows whose last record failed run again), item scores `judge_score` / `jev_expected_score` / `abs_error_vs_gemma` on the experiment traces, and aggregates posted by `report` as experiment-level scores with deterministic ids. Earlier Jev predictions are reused in the trace and marked `cached`.
  - Supersedes the "never writes to Langfuse" part of the gemma rerun in "Jev experiment design": the fail-closed stubs are gone because experiment scores now go to the experiment's own traces under other names; `overall_score` is never written by the tool (tested).
- **Alternatives:** DeepSeek-flash as reference (grades its own outputs); GPT-6 Astra (4–5x the cost of Sol for a yes/no answer on Jev); scores attached to the original pipeline traces under new names (mixes experiment data into production traces and their dashboards); local JSONL only (not traceable).
- **Consequences:** the experiment writes datasets, traces and scores to the local Langfuse project; dataset items hold agent input and output (already in the source traces). The reference run needs a valid `OPENAI_API_KEY` in `apps/back/.env`.

## 2026-12-13: Abandon Jev as a judger replacement

- **Context:** the Jev experiment (entries above; numbers in `.agent/context.md` "Jev judger experiment") compared Jev-Style 0.8B v3 with gemma4:e4b and with GPT-6 Sol as the reference judge on 300 sampled calls.
- **Decision:** keep the gemma judgers; do not adopt Jev. Against GPT-6 Sol, Jev's MAE was 0.283 against 0.178 for a constant guess, Spearman -0.16 (gemma: MAE 0.172, Spearman 0.50). Jev is faster (mean 9.5 s per call on CPU against gemma's 42.8 s over 9 timed calls), but judgers run in the background, so speed does not reach the build response. The experiment tool stays as an archived, reproducible record, and `jev-exp judge` stays usable for other judge comparisons.
- **Alternatives:** fine-tuning Jev on GPT scores (too few labels, no GPU, starts from a negative correlation, and GPT-6 Sol at about $0.01 per call is the quality being copied); removing the Jev code (numbers would no longer be reproducible from `main`).
- **Consequences:** the optional `jev` dependency group stays in `uv.lock`, outside the API image. Follow-up: gemma scores about 0.15 higher than GPT-6 Sol, most on grouping (todo).
