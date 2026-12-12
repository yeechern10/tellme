# Chat agent, learned interests, Today page and daily digest: design

Status: draft for owner approval. Date: 2026-12-12. Branch: `yeechern10/feature-chat`.

## Intent

A signed-in user gets a personal daily news briefing that gets better with use, without managing follows by hand.
They pick topics at sign-up, then chat with an agent that searches stored events and articles (and runs a live build
when nothing is stored). Everything they ask or browse about quietly raises the weight of that topic. Each day one
shared build searches the topics users care most about, and each user sees their matches on a Today page and,
if they gave an email address, by email. Users can also paste an interest summary exported from their own chat AI.

## Goals

- Onboarding: after sign-up the user must pick follows (keywords, companies, locations) before using the app.
- Chat tab: a tool-using agent answers from stored events and articles, cites them, and can start a live build.
- Interests are learned silently: chat and browsing raise per-topic scores that fade over time. No approval step.
- Explicit interests ("add Nvidia to my list", sign-up picks, imports) are pinned: always included, never fade.
- One shared daily build over all users' pinned + top learned topics.
- Today page for every user; optional email (address stored on the user) with each event sent at most once.
- An export prompt users give their own AI; its output is pasted into an import box (or into chat) and pinned.

## Non-goals

- Push channels other than email and the Today page (no Telegram, web push).
- Email address verification, password reset by email.
- Per-user builds for the daily digest.
- Changing the existing daily DAG (`build_events_daily.py`) or `POST /v1/events:build`.
- Exposing the API beyond loopback.

## Anti-goals (failure even if it works)

- Any database UUID in a chat message, tool result or prompt the LLM sees (hard constraint).
- A chat message that can spend unbounded money: live builds must be capped per user per day in code.
- Learned interests that never fade, so one burst of questions dominates the feed for months.
- A user emailed the same event twice.

## Constraints (from `.agent/context.md`)

- LLMs see short refs only (`E_n`, `A_n`, plus `J_n` for jobs here); refs per conversation, persisted.
- Prompt files are frozen: `chat_agent/v1.0.0.txt` exists and is empty (hashed). The real prompt is a new
  `chat_agent/v1.1.0.txt`; new step prompts start at `v1.0.0`; all hashes go in `tests/unit/prompt_hashes.json`.
- Judgers run in the background and never block a response.
- `POST /v1/events:build` and the DAG stay as they are.
- Settings load from `apps/back/.env`; new `CHAT_*` / `CHAT_INTEREST_*` model settings fall back to the global
  `AGENT_*` / `JUDGER_*` like every step. `CHAT_AGENT_SOURCE/MODEL` lose their own defaults (ollama 2B) and
  fall back to `AGENT_*` (DeepSeek), which handles tool calling. The ad hoc chat key check in `main.py`
  lifespan moves into `Settings.missing_required_keys`.

## Approaches considered

- **A. Free-form tool-calling agent (chosen by the owner).** The model decides per turn which tools to call. Handles
  multi-step questions ("compare Nvidia and AMD this week"). Trade-offs: needs a capable tool-calling model; the
  number of calls per turn varies (capped); the paid build is a tool, so its limit is enforced inside the tool.
- B. Fixed two-call pipeline per message (classify/extract, then answer), code decides actions. Predictable cost and
  fits `run_agent` exactly, but handles multi-step questions poorly. Not chosen.
- Interest approval (suggest-then-confirm) was considered and rejected by the owner in favour of silent learning.
- Per-user daily builds were rejected in favour of one shared build (cost scales with topics, not users).
- Chat answering from stored data only was rejected: when nothing is stored, the agent starts a live build.

## Design

### 1. Data (migration `006_chat_interests_digest.sql`)

- `users.email TEXT NULL`, trimmed and lower-cased, basic format check in the API, unique case-insensitively
  when not null (`uq_users_email_lower`). Settable at sign-up, `PATCH /v1/users/{id}`, Account tab; empty clears it.
- `users.onboarded_at TIMESTAMPTZ NULL`: set when the user finishes the sign-up pick step.
- Pinned interests = the existing follow tables (`user_keywords`, `user_locations`, `user_companies`). No change.
- Learned interests: `user_topic_interest (user_id, topic_type ['keyword'|'location'|'company'], topic_key
  [keyword id / ISO code / company id], score REAL, updated_at TIMESTAMPTZ, PRIMARY KEY (user_id, topic_type,
  topic_key))`, cascade on user delete. The score is stored as of `updated_at`; its current value is
  `score * 0.5 ^ (age / INTEREST_HALF_LIFE_DAYS)`. A signal adds weight: `score = decayed(score) + w`, as one
  upsert. A topic the user pins is still counted (harmless; pinned wins in ranking).
- Chat: `chat_conversations (id, user_id, title, created_at, updated_at)`, `chat_messages (id, conversation_id,
  role ['user'|'assistant'|'tool'], content TEXT, tool_calls JSONB NULL, tool_call_id TEXT NULL, job_id UUID NULL,
  created_at)`, `chat_refs (conversation_id, ref TEXT, kind ['event'|'article'|'job'], target_id UUID, PRIMARY
  KEY (conversation_id, ref))`. Cascade on user/conversation delete. Messages stored as the LLM saw them (refs only).
- `build_jobs.source TEXT NOT NULL DEFAULT 'api'` (`api`, `subscriptions`, `chat`, `digest`) for limits and audit.
- Digest: `digest_runs (id, job_id, status, started_at, finished_at, error, queries JSONB)` and
  `event_deliveries (user_id, event_id, channel ['email'], digest_run_id, sent_at, PRIMARY KEY (user_id,
  event_id, channel))`. The primary key is the "never sent twice" rule.

### 2. Learned-interest signals (silent)

| Signal | Topics credited | Weight (setting) |
|---|---|---|
| Chat message | topics the extraction step finds in the user's message | `INTEREST_W_CHAT` 1.0 |
| Events tab filter (logged in) | the keyword / location / company filtered on | `INTEREST_W_FILTER` 0.5 |
| Event detail opened (logged in) | the event's companies and locations (keywords are too broad) | `INTEREST_W_VIEW` 0.3 |

- Extraction (`chat_interest` step: agent + judger, prompts `v1.0.0`, schema `ChatInterestResult {companies:
  [name], locations: [ISO code], topics: [short text]}`) runs after the reply is stored, as a background task like
  judgers, so it never delays the answer. It sees only the user's message and the previous assistant message.
- Resolution: companies by `domain/companies.normalize_company_name` + aliases, created when new (as the summary
  step does); locations validated against `locations` (unknown subdivision → country, unknown country dropped);
  topic text → embed → nearest keyword by `keywords.embedding` (reuse the query in `get_event_similar_keywords`),
  accepted when cosine similarity ≥ `INTEREST_KEYWORD_MIN_SIMILARITY` (start 0.55; the builder tunes on examples).
- `GET /v1/events` and `GET /v1/events/{id}` accept an optional bearer token; with one, they record the signal.
  Without one, behaviour is unchanged (the routes stay open).
- `GET /v1/users/{id}/interests` returns pinned and learned topics with current scores (for the UI and debugging);
  `DELETE /v1/users/{id}/interests/{type}/{key}` forgets a learned topic.

### 3. Chat agent

- API (all need a session for the same user, like `/v1/users/...`): `POST /v1/users/{id}/conversations`,
  `GET .../conversations`, `GET .../conversations/{cid}` (messages + `pending_job` if a build is running),
  `POST .../conversations/{cid}/messages {content}` → the assistant's reply, `DELETE .../conversations/{cid}`.
- Agent: LangChain 1.x `create_agent` with the model from `CHAT_AGENT_*` (via `get_llm_client`), system prompt
  `chat_agent/<version>`, history = last `CHAT_HISTORY_MESSAGES` (20) stored messages, at most
  `CHAT_MAX_TOOL_CALLS` (6) tool calls per turn, Langfuse callback, `total_attempts`-style trace per turn.
  A `chat_judger` (prompt `v1.0.0`) scores each turn in the background (`overall_score`).
- Tools (all return JSON with refs only; refs allocated in `chat_refs` so `E_3` means the same event all conversation):
  - `search_events(query, since?, until?, location?, company?, keyword?, limit≤10)`: embed `query` (bge-m3, under
    the shared lock), pgvector over `events.embedding` plus the existing `GET /v1/events` filters; returns ref,
    title, short summary, date range, importance, locations, companies.
  - `get_event(ref)`: summary, keywords, locations, companies, articles (title, source, date, link).
  - `search_articles(query, since?, limit≤10)`: pgvector over `articles.embedding`; ref, title, source, date, link,
    snippet, its event's ref if any.
  - `follow(type, name)` / `unfollow(type, name)`: pin or unpin a keyword (name → nearest keyword, as above),
    location (ISO code or name) or company. Only for explicit requests (the prompt says so).
  - `start_news_search(queries[1..3], time_range pd|pw)`: submits a normal job (`source='chat'`, `user_id`); refused
    with a message when the user has used `CHAT_BUILDS_PER_USER_PER_DAY` (3) chat builds in the last 24 h. Returns
    `J_n`. The agent tells the user it is searching (~2 min; longer if another build is queued, `JOB_WORKERS` 1).
  - `import_interests(text)`: the import parser below, for when the user pastes the export into chat.
- Build follow-up: when a chat job succeeds, the job runner runs one more agent turn server-side with a tool message
  "J_n finished: N events" and stores the reply; if it fails, it stores a short failure note. The UI polls
  `GET .../conversations/{cid}` every 3 s while `pending_job` is set, as the Build tab polls jobs.
- Replies cite refs (`E_3`); the API returns, beside the text, the cited events (id, title, dates) so the UI can
  show titles and open details. The model never sees ids.

### 4. Export prompt and import

- The UI shows a copyable prompt asking the user's own AI to output exactly:

  ```
  TELLME-INTERESTS v1
  companies: Nvidia; TSMC
  locations: Malaysia; California, United States
  topics: semiconductors; interest rates; electric vehicles
  ```
- `POST /v1/users/{id}/interests:import {text}` parses this format deterministically (no LLM, so the pasted text
  cannot instruct anything), resolves each item as in §2 and pins it. Returns added / already followed / not
  matched per item. Unknown lines are ignored. Same parser behind the chat tool.

### 5. Onboarding

- After sign-up (and at login while `onboarded_at` is null) the UI shows only an "Interests" step: pick keywords,
  companies, locations, or paste an import; at least `ONBOARDING_MIN_FOLLOWS` (3) in total. Then
  `POST /v1/users/{id}/onboarding:complete` sets `onboarded_at` (422 below the minimum). Other tabs appear after.
  The backend does not block other routes for non-onboarded users (UI gate only).

### 6. Today page

- `GET /v1/users/{id}/today?since=` (default: last 24 h by `events.last_updated`; Today shows everything matching,
  sent or not). Candidates: stored listable events matching any pinned topic (the existing `list_feed_events`
  rules: keyword subtree, country covers subdivisions) or any of the user's top `DIGEST_LEARNED_TOPICS_PER_USER`
  (5) learned topics. Rank: `relevance * (0.5 + importance)`, where relevance sums matched topics: pinned 1.0,
  learned `0.7 * score / user's max learned score`. Top `TODAY_MAX_EVENTS` (20). Each event carries
  `matched_by: [{type, label, how: 'pinned'|'learned'}]`.
- UI: a Today tab replaces My feed (the feed endpoint stays).

### 7. Shared daily build and email

- `POST /v1/digests:run` (bearer `DIGEST_SERVICE_TOKEN` from `.env`; 503 when unset, 401 when wrong) and
  `GET /v1/digests/{id}` (same token). A new Airflow DAG `daily_digest.py` calls it and polls; the existing DAG is
  untouched.
- Query list: every user's pinned topics plus top 5 learned, each user's topics weighted (pinned 1.0, learned
  normalized as in §6), summed per topic across users, sorted, deduplicated, cut at `DIGEST_MAX_QUERIES` (20, the
  `EventRequest` limit). Query text as `subscription_queries` does today: company name, `<subdivision>, <country>`
  or country name, keyword label. `time_range` `pd`, language `DIGEST_LANGUAGE` (`en`). One job, `source='digest'`.
- After the job succeeds: for every user with an email, the Today list for the window since their previous
  delivery (or 24 h), minus events already in `event_deliveries`; send one email if non-empty; record deliveries
  in the same transaction as marking them sent (one user's failure does not stop the others; logged).
- SMTP in the backend: `SMTP_HOST`, `SMTP_PORT`, `SMTP_USERNAME`, `SMTP_PASSWORD`, `SMTP_FROM`, `SMTP_STARTTLS`.
  Unset → emails skipped and logged; the digest still runs and Today still works. Email body: plain text + HTML like
  the existing DAG email (title, date range, importance, summary, "why you got this").

## Calls made by Claude (not asked of the owner; easy to change)

Pinned = existing follow tables, not a large count. 30-day half-life. Signal weights and the keyword similarity
threshold above. Extraction as a separate background step (doesn't slow replies). Live-build cap 3/day, ≤3 queries.
Server-side follow-up turn when a chat build finishes. Deterministic import format, imported items pinned. Onboarding
minimum 3, UI-only gate. No email verification. New DAG instead of changing the old one. One digest job capped at 20
queries (more topics → least-wanted dropped). Today replaces My feed.

## Left to the builder

Exact prompts (within the rules above), the email template, UI layout of Chat/Today/onboarding in Gradio,
similarity threshold tuning, SQL shape of ranking, test fixtures (extend `tests/pipeline/fakes._respond` for the new
schemas; the fake chat model must emit tool calls).

## Delivery order

1. Migration, email field, onboarding step, `user_topic_interest` + interests endpoints, Events-tab signals.
2. Today endpoint + tab.
3. Chat agent, tools, conversations API, chat tab, interest extraction, chat judger.
4. Export prompt + import.
5. Digest endpoint, DAG, SMTP, deliveries.

Docs to update along the way: `CLAUDE.md` (architecture), `.agent/context.md` (runtime, settings, testing),
`.agent/decisions.md` (one entry for this design).
