# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Instructions for Claude Code

@.agent/context.md - tech stack, hard constraints, runtime details, testing layout and current baselines.
@.agent/decisions.md - decision log.
@.agent/PRD.md - product requirements.

- If I ask to save this plan, save it in a new file under `.agent/plans/`.
- When you make a design decision, append an entry to `.agent/decisions.md`.
- Update `.agent/context.md` if you make a change that affects the tech stack, runtime details, or testing layout.
- **hard constraints must not be regressed.** If a change would violate one, stop and ask me before proceeding.

## Overview

TellMe is a news-event digest system. It searches the web for news on a list of queries, clusters the articles into real-world "events" with a chain of LLM agents, stores everything in Postgres (pgvector + ltree), and returns summarized events tagged with IPTC media-topic keywords. An Airflow DAG calls the API daily and emails the result.

The real code is under `apps/`. Root `main.py`, `docs/`, `infra/`, `packages/` are placeholders. 

- `apps/back`: FastAPI backend, a uv project (Python >= 3.13, package name `tellme`, import root `app`)
- `apps/web/gradio-ui`: Gradio UI, its own uv project (package `gradio_ui`); talks to the backend API only
- `apps/dags`: standalone Airflow 3 stack (`build_events_daily.py` + its own docker-compose)
- `scripts/generate_iptc_synonyms.py`: one-off generator for `apps/back/data/iptc_media_topics_with_synonyms.json`

## Commands

Run these from `apps/back`:

```sh
uv sync                                   # install deps
uv run tellme                             # dev server on 127.0.0.1:8000 (loopback only) with reload (app.main:main)
uv run migrate                            # apply pending sql/migrations/*.sql (--status to list)
uv run init-keywords                      # sync the keywords table with the IPTC topics file (idempotent; embeds only new or changed topics)
uv run init-locations                     # sync the locations table with ISO 3166-1/3166-2 from pycountry (idempotent)
uv run ruff check app tests tools         # lint
uv run pytest                             # all tests; DB tests start pgvector via testcontainers (needs Docker)
uv run pytest tests/unit                  # fast tests only, no Docker
uv run pytest tests/pipeline/test_pipeline_characterization.py::test_second_run_attaches_new_article_to_existing_event
uv run baseline record|run|compare ...    # reproducible quality/latency baseline; compare = before/after table
uv run test-event-api --num 20            # smoke test: POSTs random leaf keywords to a running server (--job: via the job API, logs in with TELLME_USERNAME / TELLME_PASSWORD)
docker compose up -d                      # pgvector Postgres (init.sql + optional API user on first start) + API container
docker compose run --rm admin migrate     # migrations / init-keywords in the container, as the admin user
```

UI, from `apps/web/gradio-ui`: `uv run gradio-ui` serves 127.0.0.1:7860 against `TELLME_API_URL` (default `http://127.0.0.1:8000`, not `localhost`, which can resolve to `::1` where another process may hold port 8000; port via `GRADIO_SERVER_PORT`). The Account tab signs up, logs in and out, edits the profile, changes the password and deletes the account; the session (`{token, user}`) is kept in an encrypted `gr.BrowserState` (secret `TELLME_UI_SECRET`, random per process if unset) and confirmed with `GET /v1/auth/me` before any account control shows. A new account sees only the My interests step until it follows `ONBOARDING_MIN_FOLLOWS` topics and presses Done. Today shows the ranked Today events with why each matched; My interests shows follows and learned interests (Forget), the export prompt and the import box; sign-up and the profile take an optional email; the Events tab sends the session token when logged in (silent interest signals); the Build tab (needs a login) starts a job, or one from the user's follows, and polls it every 3 s; the Events tab browses events already stored (date range, IPTC keyword with its subtree, minimum importance, location (a country includes its subdivisions), company, detail view; no web search or LLM calls). Its tests (`uv run pytest`) fake the API with an httpx `MockTransport`.

Airflow, from `apps/dags`: `docker compose up -d` (needs `apps/dags/.env` with the Fernet, JWT and API secrets; see `.env.example`). The UI is at 127.0.0.1:8080. It reaches the API at `host.docker.internal:8000`.

**Containers** (`apps/back/docker/`): the image installs dependencies at build time (`uv sync --frozen --no-dev`, CPU-only torch on Linux via `[tool.uv.sources]`), runs as a non-root user, and starts uvicorn without reload. Compose reads `apps/back/.env` and overrides only the container networking: `POSTGRES_HOST=postgres`, `OLLAMA_HOST` and `LANGFUSE_BASE_URL` pointing at `host.docker.internal` (change with `DOCKER_OLLAMA_HOST` / `DOCKER_LANGFUSE_BASE_URL`). The model cache is the `tellme-hf-cache` volume. With `APP_DB_USER` and `APP_DB_PASSWORD` set, a new Postgres volume gets an API user that cannot change the schema (`sql/roles/app_user.sql`; run it by hand for an existing database) and the API connects as it; migrations then run as the admin user (`docker compose run --rm admin ...`).

First-run order: `docker compose up -d` (Postgres) → `uv run migrate` (the API refuses to start while a migration is pending) → `uv run init-keywords` (keyword matching needs the seeded table) → `uv run init-locations` (event locations are validated against it) → `uv run tellme`. A pipeline run also needs the configured LLM endpoints (e.g. a local Ollama for judgers) and Langfuse to be reachable.

**Tests** (`apps/back/tests/`, CI in `.github/workflows/backend-ci.yml`):
- `unit/`: no network, no DB. Includes the hard-constraint guards: `test_prompt_versions.py` fails if an existing prompt file changes (new version files must be added to `unit/prompt_hashes.json`), and `test_config.py` checks the settings fallbacks.
- `db/`, `pipeline/`: a fresh pgvector database per test (`tests/db_fixtures.py`, built from `init.sql` + migrations). `pipeline/fakes.py` fakes search, fetch, embeddings, tokenizer and LLMs at the seams the pipeline imports (`get_llm_client` is patched in each step module). The fake LLM answers from the real prompt input and records every message.
- Markers: `characterization` records current behaviour that refactors must keep (never a known bug); `target` describes corrected behaviour and is written failing before the fix; `db` needs Docker.

The smallest end-to-end check against a running server is `uv run test-event-api --num 1`, or one request by hand:

```sh
curl -X POST http://127.0.0.1:8000/v1/events:build -H "Content-Type: application/json" \
  -d '{"query_list": ["central bank interest rates"], "time_range": "pd", "language": "en"}'
```

The same build as a job (returns a `job_id` at once; poll until `status` is `succeeded` or `failed`):

```sh
curl -X POST http://127.0.0.1:8000/v1/jobs -H "Content-Type: application/json" \
  -d '{"query_list": ["central bank interest rates"], "time_range": "pd", "language": "en"}'
curl http://127.0.0.1:8000/v1/jobs/<job_id>
```

Every build calls paid search and LLM APIs and writes to the DB. Don't repeat runs casually; keep `query_list` short and `time_range` at `pd` when testing.

## Configuration

- All settings live in `app/core/config.py` (pydantic-settings). They load from `apps/back/.env` (`app/core/paths.py:ENV_PATH`), not from the repo root.
- Every pipeline step has an agent and a judger: `ARTICLE_EVENT_GROUPING`, `EVENT_RESOLUTION`, `UNCERTAIN_RESOLUTION`, `EVENT_SUMMARY`, `EVENT_KEYWORD_MATCHING` (`Settings.STEP_PREFIXES`). Each one's `<STEP>_<AGENT|JUDGER>_SOURCE/MODEL` falls back to the global `AGENT_*` or `JUDGER_*` (`_apply_config_fallbacks`).
- Supported sources are `ollama`, `deepseek`, and `openai` (`app/packages/get_llm_client.py`). API keys are resolved per source by `Settings._get_api_key`. To add a provider, change both places.
- `SEARCH_API` must be `brave` (the only implemented search; `serper` is rejected at load) with `BRAVE_SEARCH_API_KEY`.
- Startup fails if any key the configured search or step sources need is unset (`Settings.missing_required_keys`). Langfuse keys are needed for tracing.

## Architecture

**Request flow:** `POST /v1/events:build` (`app/api/v1/events.py`, body `EventRequest`: `query_list`, `time_range` of pd/pw/pm/py, `language`) calls `app/core/pipeline.py:article_event_pipeline`. The call is synchronous and runs for a long time; the DAG allows a 900 s timeout. `build_events` is a plain `def`, so FastAPI runs it in its threadpool and other requests (`/health`) are served during a build. The embedding model (`BAAI/bge-m3`) and the tokenizer are loaded once in the FastAPI lifespan and passed in through `request.app.state`.

**Job API** (`app/api/v1/jobs.py`, `app/core/jobs.py`): `POST /v1/jobs` takes the same `EventRequest`, stores a `build_jobs` row and returns `202 {job_id, status}` (or `200` with the active job when the same request is already queued or running). `GET /v1/jobs/{job_id}` returns `status` (queued/running/succeeded/failed), `error`, `failed_events` (events left out because a step failed) and `result` (an `EventResponse`). Jobs run `pipeline.build` on their own executor (`JOB_WORKERS`, default 1); a job is `succeeded` only once its result is stored, and its judgers are queued only after that, on a separate executor. At startup, jobs a previous process left queued or running are marked failed (not re-run) and finished jobs older than `JOB_RETENTION_DAYS` are deleted. Read endpoints for the UI: `GET /v1/events` (filters `since`, `until`, `keyword` = an IPTC `source_id` including the keywords below it, `min_importance`, `limit`, `offset`; newest first), `GET /v1/events/{id}` and `GET /v1/keywords` (the tree in depth-first order with event counts; `used=true` for keywords with events). Stored events carry their `id`, `locations` and `companies`; the `/v1/events:build` response shape is unchanged. The Airflow DAG still uses `/v1/events:build`.

**Locations, companies, users** (`app/api/v1/entities.py`, `app/api/v1/users.py`, `app/db/users.py`): `GET /v1/events` also filters by `location` (an ISO code; a country includes its subdivisions) and `company` (a name or alias); an unknown one is a 422. `GET /v1/locations` and `GET /v1/companies` (`query`, `used`) list them with distinct event counts. Accounts (`app/api/v1/auth.py`, `app/core/security.py`): `POST /v1/auth/signup {username, password, country_code?, user_language?, email?}` and `POST /v1/auth/login` return `{token, expires_at, user}`; `POST /v1/auth/logout` (idempotent) and `GET /v1/auth/me`. Tokens are opaque bearer tokens; the `sessions` table stores only their sha256, expiry is fixed at issue (`SESSION_TTL_DAYS`, 30). Passwords are stdlib scrypt hashes (parameters in the stored string, rehashed on login when weaker). Usernames are trimmed and lower-cased (3–32 of `a-z0-9._-`, some reserved, unique case-insensitively). Failed logins are limited in memory per account and per client IP (`LOGIN_MAX_FAILURES_*`, `LOGIN_FAILURE_WINDOW_SECONDS`). The optional email (for the daily digest) is trimmed, lower-cased and unique case-insensitively; `PATCH` with `""` clears it. `POST /v1/users/{id}/onboarding:complete` sets `onboarded_at` once the user follows at least `ONBOARDING_MIN_FOLLOWS` (3) keywords, locations or companies (422 otherwise); the UI shows only the interest step until then. Every `/v1/users/{id}...` route needs a session for that same id (`deps.own_user`: 401 without one, 403 for any other id). Users (`GET/PATCH/DELETE /v1/users/{id}`, `PUT /v1/users/{id}/password` which logs out the user's other sessions) subscribe with `PUT|DELETE /v1/users/{id}/keywords/{source_id}`, `/locations/{code}` and `PUT /v1/users/{id}/companies {name}` (creates the company if new) / `DELETE .../companies/{company_id}`; `GET /v1/users/{id}/subscriptions` lists them. `GET /v1/users/{id}/feed` returns stored events matching any subscription (keyword subtree; a country covers its subdivisions, a subdivision only itself), each with `matched_by: [{type, label}]`; it is the hook for a future push job (not built). `POST /v1/jobs:subscriptions {time_range, language}` submits a normal job whose queries are the caller's followed companies (first) and locations, at most `SUBSCRIPTION_MAX_QUERIES` (1–20). `POST /v1/jobs` and `/v1/jobs:subscriptions` need a session and store the submitter in `build_jobs.user_id` (audit only; `SET NULL` when the user is deleted). `POST /v1/events:build`, `GET /v1/jobs/{id}` and the read endpoints stay open, and the API still binds to loopback only (standalone `127.0.0.1`, compose `127.0.0.1:8000:8000`).

**Interests** (`app/db/interests.py`, `app/core/interests.py`): a user's interests are *pinned* (the follow tables above: sign-up picks, explicit requests, imports; never fade) and *learned* (`user_topic_interest`: one score per keyword, location or company, stored as of `updated_at` and halving every `INTEREST_HALF_LIFE_DAYS`). Learned scores rise silently: chat (`INTEREST_W_CHAT`), Events-tab filters (`INTEREST_W_FILTER`: `GET /v1/events` with a session token) and opening an event (`INTEREST_W_VIEW`: `GET /v1/events/{id}` with a token credits its locations and companies, not its keywords). Those read routes stay open; without a token nothing is recorded, and a failed signal write never fails the read. `resolve_keyword` (nearest keyword embedding, at least `INTEREST_KEYWORD_MIN_SIMILARITY`), `resolve_location` (ISO code, unknown subdivision → country, name, or `<subdivision>, <country>`) and `resolve_company` (name or alias, optionally created) map free text to topics. `GET /v1/users/{id}/interests` lists both kinds; `DELETE /v1/users/{id}/interests/{type}/{key}` forgets a learned one. `GET /v1/interests:export-prompt` (open) is a prompt for the user's own chat AI, which answers with a `TELLME-INTERESTS v1` block (`companies:` / `locations:` / `topics:` lines, items split by `;`); `POST /v1/users/{id}/interests:import {text}` parses it with code (`app/core/interest_import.py`, never an LLM), follows every item that resolves and reports each as `added`, `already` or `not_matched` (422 without the header).

**Today** (`app/db/today.py`): `GET /v1/users/{id}/today?since=` (default the last 24 h, by `events.last_updated`) returns at most `TODAY_MAX_EVENTS` listable events matching the user's follows (weight 1.0) or top `DIGEST_LEARNED_TOPICS_PER_USER` learned topics (weight `0.7 * score / highest learned score`), ranked by summed weight times `(0.5 + importance)`, each with `rank` and `matched_by: [{type, label, how: pinned|learned}]`. The matching rules are the feed's. The digest uses the same query with `exclude_delivered_channel='email'`.

**Chat** (`app/chat/`, `app/api/v1/chat.py`, `app/db/chat.py`): `POST|GET /v1/users/{id}/conversations`, `GET|DELETE .../conversations/{cid}` (user and assistant messages plus `pending_job` while a chat build runs) and `POST .../conversations/{cid}/messages {content}` → `{message, cited_events, pending_job}`. A turn (`chat/agent.run_turn`) runs LangChain `create_agent` with the `CHAT_AGENT_*` model (falls back to `AGENT_*`), prompt `chat_agent/<version>`, the last `CHAT_HISTORY_MESSAGES` stored messages and at most `CHAT_MAX_TOOL_CALLS` tool calls (past that it answers that it could not finish). Tools (`chat/tools.py`): `search_events` (pgvector over `events.embedding` with date, location, company and topic filters), `get_event`, `search_articles`, `follow` / `unfollow` (explicit requests only), `import_interests` and `start_news_search` (a normal job with `source='chat'` and `conversation_id`, at most `CHAT_BUILD_MAX_QUERIES` queries and `CHAT_BUILDS_PER_USER_PER_DAY` per user per 24 h, checked in code). Tool results and stored messages carry per-conversation refs from `chat_refs` (`E_n`, `A_n`, `J_n`; `chat/refs.ConversationRefs`), never ids; `cited_events` maps the reply's known `E_n` refs to events and drops invented ones. Each turn queues `chat_judger` in the response's background tasks. `JobRunner.on_finished` callbacks run on a follow-up executor after a job is terminal; `chat_job_followup` then runs one more turn with a server note (`[note] J_n finished/failed`, stored as a user message with `job_id`, hidden from the UI). After the reply, a background task (`chat/extract.extract_and_record`) runs the `chat_interest` step (agent + judger prompts, schema `ChatInterestResult`: companies, ISO location codes, topics) through `run_agent` on the user's message and the previous reply, resolves each item and raises its learned score by `INTEREST_W_CHAT`; failures are logged, never shown. Tests patch `app.chat.agent.get_llm_client` with `tests/chat_fakes.ScriptedChatModel`.

**Daily digest** (`app/core/digest.py`, `app/core/mailer.py`, `app/api/v1/digests.py`): `POST /v1/digests:run` and `GET /v1/digests/{id}` need `Authorization: Bearer <DIGEST_SERVICE_TOKEN>` (503 when the setting is unset, 401 when wrong). A run ranks topics across all users (follows 1.0, top learned as in Today), turns the best `DIGEST_MAX_QUERIES` into queries (company name, `<subdivision>, <country>`, country, keyword label) and submits one normal job (`source='digest'`, `pd`, `DIGEST_LANGUAGE`); a second POST while a run is active returns it, and no topics means no build. When the job ends (`digest_job_followup` on `JobRunner.on_finished`), `build_status` is recorded and, after a success, `deliver_digest` emails each user with an address Today's events of the last 24 h: each `(user, event, 'email')` is claimed in `event_deliveries`, sent over SMTP outside any transaction, then marked `sent`; a failed send releases its claims; a claim older than 15 minutes may be retried (at-least-once across a crash, never twice after a recorded send). `delivery_status` (succeeded, partial, failed, skipped without SMTP) is kept apart from the build's. SMTP comes from `SMTP_*`; without `SMTP_HOST` or `SMTP_FROM` no email is sent. The Airflow DAG `apps/dags/daily_digest.py` (07:00 Asia/Kuala_Lumpur) starts a run and polls it; `build_events_daily` is unchanged.

**Pipeline stages** (`article_event_pipeline`):
1. `packages/collect_news.collect_article_pipeline`: search (queries in parallel), dedupe, store, fetch full text (cloudscraper + trafilatura; `FETCH_CONCURRENCY` pages at once, `FETCH_PER_HOST` per site, pages unfinished after `FETCH_TOTAL_TIMEOUT_SECONDS` count as failed; only timeouts, 429 and 5xx are retried), embed (`llm/embedding.embed_texts` batches texts by length, since a batch is padded to its longest text), and write back the articles.
2. Look up DB context. For each article, find existing linked events (`db/retrieve.get_article_event`) and pgvector-similar articles (`get_similar_articles`).
3. `llm/grouping.group_articles_by_event`: an LLM groups the new articles into candidate events and marks non-event or uncertain articles. Input that would not fit the agent's context (or more than 100 articles) is grouped in batches; group refs get a batch prefix (`B2_G_1`).
4. `llm/resolution.event_resolution` (per group): an LLM decides whether to attach the group to an existing event (a similar-article event or one from the same batch) or create a new one.
4b. `llm/uncertain.resolve_uncertain_articles`: articles grouping or resolution left uncertain are reviewed with their text (up to 8 per call, 4,000 characters each) against the run's candidate events: matched, made a new event, discarded as non-events, or left out if still uncertain. `UNCERTAIN_RESOLUTION_ENABLED=false` turns it off.
5. `llm/summary.event_summary` (per new or updated event): an LLM writes the summary and importance score from the JSON its prompt documents (`event` with the current summary + `articles`, oldest first, split into batches by `get_contents`; each batch sees the previous batch's summary). Prompt v1.1.0 also returns the event's complete `locations` (ISO country / subdivision codes; an unknown subdivision falls back to its country, an unknown country is dropped) and `companies` (canonical names, matched to stored companies by `domain/companies.normalize_company_name` and aliases, created when new); the final batch's lists replace the stored ones, and an answer without them (v1.0.0) leaves them alone. Then the event, its relationships, locations and companies are written to the DB here. An event with no article text at all is not stored.
6. `llm/match_keyword.match_keywords_to_event`: an LLM picks IPTC keywords from embedding-similar candidates.

Steps 5 and 6 run as one chain per event (`process_events`), `EVENT_CONCURRENCY` events at a time, each in a copy of the request's context so its Langfuse spans stay in the build's trace. An event whose chain raises is logged with the trace id and left out of the response; the others go on. Grouping and resolution stay sequential (each group sees the events created for the groups before it). The tokenizer and the embedding model are shared, so they are used behind locks.

**Pipeline state and ref-ID indirection** (see hard constraints in `.agent/context.md`): `article_event_pipeline` runs the stages `collect`, `load_context`, `group`, `resolve`, `process_events` (summary + keywords per event), `output` over one `PipelineState` (dicts of domain objects from `app/domain/entities.py`, keyed by UUID; events created in the run are keyed `new_event_N`). LLMs see only short refs from `llm/refs.RefMap`: the state holds one map for articles (`A_n`) and one for events (`E_n`, and `new_event_N` for events created in the run); keyword matching builds a `K_n` map per prompt. Refs live in these maps, never on the entities. `RefMap.ids()` drops refs the model invented. When you change agent output schemas, keep the ref fields consistent.

**Agent call pattern** (`llm/agent_runner.py`): each step builds its input and calls `run_agent(step, user_content, score_ref=...)`. `PipelineSteps.from_settings` builds one `AgentStep` per step (model, prompt version, temperature, retries, output schema, judger) from the settings after fallbacks. `run_agent` does:
- the prompt `<step>_agent/<version>`, then `get_llm_client` → `get_structured_output_client` (DeepSeek is forced to `json_mode`);
- `llm/invoke.invoke_with_retries`, which falls back to manual `parse_fn` parsing when auto-parsing fails, retries with jittered exponential backoff, and does not retry 4xx errors other than 408/429. Clients come from a cache keyed by their settings, with `LLM_TIMEOUT_SECONDS` and SDK retries off; Ollama clients ask for `OLLAMA_NUM_CTX` tokens, and the summary input budget is capped to it;
- a Langfuse `total_attempts` score;
- queues `llm/evaluation/llm_judger.score_agent_output` as a FastAPI `BackgroundTask`. Judgers return a single plain-text numeric score, parsed by `parse_single_score`, which is posted to Langfuse as `overall_score`.

Both score ids include the step's `score_ref` (group or event ref), so each agent call gets its own scores in a trace. `run_agent(..., judge=False)` skips the judger: a summary written over several batches is judged once, on the final batch. The judger shortens the middle of the agent input when the message would not fit its context window (`fit_agent_input`); the agent output is never cut. Tests and `tools/baseline.py` patch `get_llm_client`, `get_client`, `get_structured_output_client` and `invoke_with_retries` in `app.llm.agent_runner`.

Output schemas are pydantic models in `app/llm/outputs/`.

**Prompts are versioned files.** They live at `app/llm/prompts/<agent_or_judger_name>/vX.Y.Z.txt`, and each directory has a `CHANGELOG.md`. `"latest"` resolves to the highest semver file, and `deprecated *.txt` names sort lowest. Prompt-version settings are checked at startup, so a missing version fails fast. Langfuse metadata records `prompt_version`, which is why existing version files are frozen (hard constraint).

**Adding a pipeline step** (agent + judger) touches:
- `app/core/config.py`: `<STEP>_AGENT_*` / `<STEP>_JUDGER_*` source, model and prompt-version fields; the step prefix in `STEP_PREFIXES` (used by `_apply_config_fallbacks` and `missing_required_keys`); `_PROMPT_DIRS` entries.
- `app/llm/prompts/<step>_agent/` and `<step>_judger/`, each with `v1.0.0.txt` and `CHANGELOG.md`; their hashes in `tests/unit/prompt_hashes.json`.
- Its schema name in `STEPS` and its pipeline function in `STAGES` in `tools/baseline.py`, and an answer for its schema in `tests/pipeline/fakes._respond`.
- An output schema in `app/llm/outputs/`.
- An `AgentStep` in `PipelineSteps.from_settings` (`app/llm/agent_runner.py`), a step module in `app/llm/` that builds the input and calls `run_agent`, and the call in `article_event_pipeline`.

**Database:** the schema is in `apps/back/sql/init.sql` and uses the pgvector and ltree extensions. Keywords are an IPTC topic tree stored as an ltree `path`. Migration `005` adds `users.password_hash`, a case-insensitive unique username index, `sessions` (when missing) with `last_used_at`, and `build_jobs.user_id`. Migration `004` adds `locations` (ISO codes as keys; every subdivision's parent is its country), `companies` (`normalized_name` unique, `aliases` / `normalized_aliases`; company writes take an advisory lock so an alias belongs to one company), `event_locations`, `event_companies`, `user_locations` and `user_companies` (`user_keywords` was already in `init.sql`). Schema changes go in `sql/migrations/` (see Commands). Connections come from `app/db/connect_db.py`: the API opens one `psycopg_pool.ConnectionPool` in the lifespan (`app.state.db`, size `DB_POOL_MAX_SIZE`) and passes it to the pipeline as `db`; CLI tools and tests use `DirectDatabase` (a fresh connection per unit of work). Each unit of work (storing the collected articles, loading context, marking discarded articles, each event's summary write, each event's keyword write) takes its own connection with `db.connection()` and commits or rolls back on its own; connections are never shared between threads. The pgvector adapter is registered on every connection. Read helpers in `db/retrieve.py` are batched (`= ANY(%s)`) and skip article text and embeddings for context-only articles; the similar-article search passes the query vector as a parameter so the HNSW index is used. The insert, update and retrieve helpers in `app/db/` take a cursor or connection and raise on DB errors; insert helpers are upserts (`ON CONFLICT`) wrapped in `connection.transaction()`, which is a savepoint inside the caller's transaction, so one failed write does not abort the rest.

**Logging:** `packages/logger.get_logger(name)` writes to the console and to `apps/back/logs/<name>.log`.
