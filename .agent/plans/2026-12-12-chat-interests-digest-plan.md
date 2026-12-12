# Chat agent, learned interests, Today page and daily digest: implementation plan

> **For agentic workers:** Execute this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** logged-in users chat with a tool-using agent over stored events and articles (with capped live builds), their interests are learned silently and fade, and each day one shared build feeds a ranked Today page and an optional email.

**Architecture:** new tables in migration `006`; interests (pinned = existing follow tables, learned = `user_topic_interest` with exponential decay) in `app/db/interests.py` + `app/core/interests.py`; the chat agent is LangChain `create_agent` over tools in `app/chat/`, with per-conversation refs persisted in `chat_refs`; Today and digest ranking share one query in `app/db/today.py`; the digest runs as a normal job (`source='digest'`) triggered by a new Airflow DAG and delivers by SMTP from the backend.

**Tech Stack:** Python 3.13, FastAPI, psycopg 3 + pgvector, LangChain 1.x (`langchain.agents.create_agent`), Langfuse, bge-m3 embeddings, stdlib `smtplib`, Gradio 6, Airflow 3.

**Spec:** `.agent/plans/2026-12-12-chat-interests-digest-design.md` (read it with this plan; § numbers below refer to it).

## Global Constraints

- LLMs never see database UUIDs: every chat tool result, stored chat message and prompt uses refs `E_n` (events), `A_n` (articles), `J_n` (jobs), allocated per conversation in `chat_refs`.
- Existing prompt files are never edited. New: `chat_agent/v1.1.0.txt`, `chat_judger/v1.0.0.txt`, `chat_interest_agent/v1.0.0.txt`, `chat_interest_judger/v1.0.0.txt`, each directory with `CHANGELOG.md`; hashes added to `tests/unit/prompt_hashes.json`.
- Judgers and interest extraction run as background tasks, never before the chat reply is returned.
- `POST /v1/events:build`, its shapes and `apps/dags/build_events_daily.py` are unchanged.
- Settings in `apps/back/.env`; chat and interest steps use the existing per-step fallback mechanism. Add the needed prefixes once in Task 1; add prompt-version settings and prompt-directory registrations alongside their prompt files in Tasks 8 and 9.
- New settings and defaults (exact): `INTEREST_HALF_LIFE_DAYS=30`, `INTEREST_W_CHAT=1.0`, `INTEREST_W_FILTER=0.5`, `INTEREST_W_VIEW=0.3`, `INTEREST_KEYWORD_MIN_SIMILARITY=0.55`, `ONBOARDING_MIN_FOLLOWS=3`, `CHAT_HISTORY_MESSAGES=20`, `CHAT_MAX_TOOL_CALLS=6`, `CHAT_BUILDS_PER_USER_PER_DAY=3`, `CHAT_BUILD_MAX_QUERIES=3`, `TODAY_MAX_EVENTS=20`, `DIGEST_LEARNED_TOPICS_PER_USER=5`, `DIGEST_MAX_QUERIES=20`, `DIGEST_LANGUAGE="en"`, `DIGEST_SERVICE_TOKEN: SecretStr|None=None`, `SMTP_HOST: str|None=None`, `SMTP_PORT=587`, `SMTP_USERNAME: str|None=None`, `SMTP_PASSWORD: SecretStr|None=None`, `SMTP_FROM: str|None=None`, `SMTP_STARTTLS=True`. Per-step source/model/prompt-version fields follow existing config conventions and are added with their tasks.
- Ranking weights (exact): pinned topic 1.0; learned topic `0.7 * score / max learned score of that user`; event rank `relevance * (0.5 + importance)` with importance null → 0.
- Every `/v1/users/{id}/...` route uses `Depends(own_user)` (401/403 as today). The API stays on loopback.
- Run backend commands from `apps/back` (`uv run pytest ...`, `uv run ruff check app tests tools`); UI from `apps/web/gradio-ui`.

## Review Focus

1. **A user with no learned topics and no follows** (fresh account, skipped onboarding via API): Today returns `[]`, digest query building skips them, ranking never divides by a zero max score. → test in Task 5 and Task 10.
2. **The model cites a ref it invented or one from another conversation** (`E_99`): tools return `{"error": "unknown ref E_99"}` and the reply's `cited_events` drops it; never a 500. → test in Task 7.
3. **A chat build that fails or a server restart while a chat build runs**: the conversation gets a failure note (or, after restart, `pending_job` stops being reported because the job is `failed`), and the UI stops polling. → test in Task 8.
4. **Two emails for the same event**: a digest re-run on the same day, or an event updated after it was sent, sends nothing for it again (`event_deliveries` primary key). → test in Task 10.
5. **Import text with junk**: blank lines, unknown headers, duplicates, a missing `TELLME-INTERESTS v1` header, an item that matches nothing: 422 only for the missing header; everything else is reported per item, nothing raises. → test in Task 4.

---

### Task 1: Migration 006, settings, decision entry

**Files:**
- Create: `apps/back/sql/migrations/006_chat_interests_digest.sql`
- Modify: `apps/back/app/core/config.py`, `apps/back/app/main.py` (drop the ad hoc `chat_agent_api_key` check in `lifespan`), `apps/back/app/db/schema.py` (TABLE_NAMES for the new tables)
- Modify: `apps/back/tests/db/test_migrations.py`, `apps/back/tests/unit/test_config.py`
- Modify: `.agent/decisions.md` (one entry "Chat agent, learned interests, Today and daily digest", from the spec's Approaches and Calls sections), `.agent/context.md` (new settings in Runtime)

**Interfaces:**
- Produces: tables `user_topic_interest`, `chat_conversations`, `chat_messages`, `chat_refs`, `digest_runs`, `event_deliveries`; columns `users.email`, `users.onboarded_at`, `build_jobs.source`, and the chat-build conversation association; all scalar settings in Global Constraints; `Settings.STEP_PREFIXES` including `"CHAT", "CHAT_INTEREST"`. Prompt-version settings are added with their prompt files in Tasks 8 and 9.

- [ ] **Step 1: Write the failing tests**

In `test_migrations.py` add the six table names to the expected-tables list, plus:

```python
def test_006_columns(fresh_db):
    with fresh_db.connect() as conn:
        cols = {(t, c) for t, c in conn.execute(
            "SELECT table_name, column_name FROM information_schema.columns WHERE table_schema = 'public'")}
    assert {("users", "email"), ("users", "onboarded_at"), ("build_jobs", "source")} <= cols

def test_email_unique_case_insensitive(fresh_db):
    with fresh_db.connect() as conn:
        conn.execute("INSERT INTO users (username, email) VALUES ('a', 'X@y.com')")
        with pytest.raises(psycopg.errors.UniqueViolation):
            conn.execute("INSERT INTO users (username, email) VALUES ('b', 'x@Y.com')")
```

In `test_config.py`:

```python
def test_chat_steps_fall_back_to_globals():
    s = Settings(_env_file=None, AGENT_SOURCE="deepseek", AGENT_MODEL="m", JUDGER_SOURCE="ollama", JUDGER_MODEL="j")
    assert (s.CHAT_AGENT_SOURCE, s.CHAT_AGENT_MODEL) == ("deepseek", "m")
    assert (s.CHAT_INTEREST_JUDGER_SOURCE, s.CHAT_JUDGER_MODEL) == ("ollama", "j")
    assert s.CHAT_BUILDS_PER_USER_PER_DAY == 3 and s.INTEREST_HALF_LIFE_DAYS == 30
```

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/db/test_migrations.py tests/unit/test_config.py -v`
Expected: FAIL (missing tables/columns; `CHAT_AGENT_SOURCE == "ollama"`).

- [ ] **Step 3: Write the migration and settings**

Migration per spec §1, plus: `CHECK (topic_type IN ('keyword','location','company'))`; `CREATE UNIQUE INDEX uq_users_email_lower ON users (lower(email)) WHERE email IS NOT NULL`; `chat_messages` index on `(conversation_id, created_at)`; `chat_conversations` index on `(user_id, updated_at DESC)`; `build_jobs.source TEXT NOT NULL DEFAULT 'api'` with index `(user_id, source, created_at)` and a nullable conversation association for chat jobs; `event_deliveries` has `status` (`claimed`/`sent`), `claimed_at` and `sent_at`, keyed by `(user_id,event_id,channel)` so active claims can be leased and expired claims retried; `digest_runs` records build and delivery outcomes separately. Settings: source/model fields are optional to enable existing fallback; add scalar settings here, and add prompt-version fields plus `_PROMPT_DIRS` entries with prompt files in Tasks 8 and 9. Keep `chat_agent_api_key` until references are checked; remove the ad hoc startup check only if normal missing-key validation replaces it.

- [ ] **Step 4: Run them to verify they pass**

Run: `uv run pytest tests/db/test_migrations.py tests/unit -v`
Expected: PASS.

- [ ] **Step 5: Commit**

`git commit -m "Migration 006 and settings for chat, interests and digest"` (migration, config, main, schema, tests, `.agent/*`).

---

### Task 2: Email on accounts and the onboarding step

**Files:**
- Modify: `apps/back/app/api/v1/auth.py` (`SignupRequest.email: Optional[str]`), `apps/back/app/api/v1/users.py` (`UserUpdate.email`, `UserShow.email`, `UserShow.onboarded_at`, new route), `apps/back/app/db/users.py`, `apps/back/app/core/security.py`
- Test: `apps/back/tests/db/test_auth_api.py`, `apps/back/tests/db/test_users_feed_api.py`, `apps/back/tests/unit/test_security.py`

**Interfaces:**
- Produces: `security.normalize_email(value: str | None) -> str | None` (strip, lower; `""` → `None`; raises `ValueError` unless it matches `^[^@\s]+@[^@\s]+\.[^@\s]+$` and is ≤ 254 chars); `db_users.create_user(..., email: Optional[str] = None)`; `db_users.follow_count(cursor, user_id) -> int` (keywords + locations + companies); `db_users.complete_onboarding(cursor, user_id) -> datetime`; `POST /v1/users/{id}/onboarding:complete` → `UserShow`. User dicts returned everywhere now include `email`, `onboarded_at`.

- [ ] **Step 1: Write the failing tests**

```python
def test_normalize_email():
    assert security.normalize_email("  A@B.co ") == "a@b.co"
    assert security.normalize_email("") is None
    with pytest.raises(ValueError):
        security.normalize_email("not-an-email")
```

In `test_auth_api.py`: signup with `email="Me@X.com"` returns `user.email == "me@x.com"`; a second signup with `"me@X.com"` is 409; a bad email is 422. In `test_users_feed_api.py`: `PATCH` with `email=""` clears it; `POST .../onboarding:complete` with 2 follows is 422 (`ONBOARDING_MIN_FOLLOWS` 3), with 3 follows returns `onboarded_at` not null, and a second call keeps the first timestamp; another user's id is 403.

- [ ] **Step 2: Run to verify they fail**

Run: `uv run pytest tests/unit/test_security.py tests/db/test_auth_api.py tests/db/test_users_feed_api.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement**

Email conflicts: catch `UniqueViolation` on `uq_users_email_lower` → 409 "email already in use". `complete_onboarding` is `UPDATE ... SET onboarded_at = COALESCE(onboarded_at, now()) RETURNING onboarded_at`.

- [ ] **Step 4: Run to verify they pass** (same command). Expected: PASS.

- [ ] **Step 5: Commit** `"Optional email on accounts; onboarding completion"`, and update `CLAUDE.md` (Accounts paragraph).

---

### Task 3: Interest store, topic resolution, interests API, browsing signals

**Files:**
- Create: `apps/back/app/db/interests.py`, `apps/back/app/core/interests.py`
- Modify: `apps/back/app/api/v1/users.py` (two routes), `apps/back/app/api/v1/events.py` (optional session on `GET /v1/events`, `GET /v1/events/{id}`), `apps/back/app/api/deps.py`
- Test: `apps/back/tests/db/test_interests.py`, `apps/back/tests/unit/test_interests.py`

**Interfaces:**
- Produces (`app/db/interests.py`):
  - `Topic = tuple[str, str]` — `(topic_type, topic_key)`; key is keyword UUID text, ISO code, or company UUID text.
  - `add_signals(cursor, user_id: UUID, topics: Iterable[Topic], weight: float, half_life_days: float) -> None` — one upsert per distinct topic: `score = score * 0.5 ^ (extract(epoch from now()-updated_at)/86400/half_life) + weight`, `updated_at = now()`.
  - `learned_topics(cursor, user_id: UUID, half_life_days: float, limit: Optional[int] = None) -> list[dict]` — `{topic_type, topic_key, label, score}` (decayed, desc), labels joined from keywords/locations/companies.
  - `forget_topic(cursor, user_id, topic_type, topic_key) -> bool`.
- Produces (`app/core/interests.py`):
  - `resolve_keyword(cursor, text: str, embedding_model, min_similarity: float) -> Optional[UUID]` — embed with `llm.embedding.embed_texts`, nearest `keywords.embedding`, accepted when `1 - distance >= min_similarity`.
  - `resolve_location(cursor, value: str) -> Optional[str]` — ISO code if known; else exact case-insensitive name match on `locations.name` (country preferred); unknown subdivision code → its country; else `None`.
  - `resolve_company(cursor, name: str, create: bool) -> Optional[UUID]` — `db.insert_record.find_company`, else `upsert_company` when `create`.
  - `decayed(score: float, age_days: float, half_life_days: float) -> float` (pure).
- Routes: `GET /v1/users/{id}/interests` → `{"pinned": <get_subscriptions shape>, "learned": [{type, key, label, score}]}`; `DELETE /v1/users/{id}/interests/{topic_type}/{topic_key}` → 204, 404 when absent.
- `deps.optional_user(request, credentials) -> Optional[dict]` — like `current_user` but `None` when no/invalid token (never 401).

- [ ] **Step 1: Write the failing tests**

```python
def test_decayed_halves_per_half_life():
    assert decayed(4.0, 30, 30) == pytest.approx(2.0)
    assert decayed(4.0, 0, 30) == 4.0

def test_signals_accumulate_and_decay(app_db, stored_user):  # stored_user: user + keyword 'rates' + company
    with app_db.connect() as conn:
        cur = conn.cursor(row_factory=dict_row)
        add_signals(cur, uid, [("company", nvidia_id), ("company", nvidia_id)], 1.0, 30)  # duplicate counted once
        conn.execute("UPDATE user_topic_interest SET updated_at = now() - interval '30 days'")
        add_signals(cur, uid, [("company", nvidia_id)], 1.0, 30)
        [row] = learned_topics(cur, uid, 30)
    assert row["score"] == pytest.approx(1.5, abs=0.01) and row["label"] == "Nvidia"
```

API tests: `GET /v1/events?company=Nvidia` with a token adds a `company` signal of 0.5; without a token adds nothing and still returns 200; `GET /v1/events/{id}` with a token credits the event's companies and locations with 0.3 each and no keywords; `DELETE .../interests/company/<id>` → 204 then 404. `resolve_location(cur, "malaysia") == "MY"`, `resolve_location(cur, "US-ZZ") == "US"`, `resolve_keyword` with the fake embeddings (`tests/pipeline/fakes.FakeEmbeddings`) returns the keyword whose label matches and `None` for unrelated text.

- [ ] **Step 2: Run to verify they fail**

Run: `uv run pytest tests/unit/test_interests.py tests/db/test_interests.py -v` — Expected: FAIL (modules missing).

- [ ] **Step 3: Implement** the functions above; signal writes in the event routes run on the same connection after the read and must not fail the read (log and continue on DB error).

- [ ] **Step 4: Run to verify they pass** (same command, plus `tests/db/test_ui_endpoints.py` unchanged). Expected: PASS.

- [ ] **Step 5: Commit** `"Learned interests: store, decay, resolution, browsing signals"`; `CLAUDE.md` gets an "Interests" paragraph.

---

### Task 4: Export prompt and import

**Files:**
- Create: `apps/back/app/core/interest_import.py`
- Modify: `apps/back/app/api/v1/users.py`
- Test: `apps/back/tests/unit/test_interest_import.py`, `apps/back/tests/db/test_interests.py`

**Interfaces:**
- Consumes: `resolve_keyword`, `resolve_location`, `resolve_company` (Task 3); `db_users.subscribe_*`.
- Produces:
  - `EXPORT_PROMPT: str` — the copy users give their AI (asks for exactly the block in spec §4, one line per header, items separated by `;`, nothing else).
  - `parse_interests(text: str) -> dict[str, list[str]]` — keys `companies`, `locations`, `topics`; raises `ValueError("missing TELLME-INTERESTS v1 header")`; header line may have surrounding whitespace or sit inside a ``` fence; header names case-insensitive; items stripped, empties dropped, duplicates (case-insensitive) dropped, each list capped at 50.
  - `import_interests(cursor, user_id, text, embedding_model, settings) -> list[dict]` — per item `{"type", "text", "status": "added"|"already"|"not_matched", "label": Optional[str]}`; companies created when new; topics via `resolve_keyword`.
  - `GET /v1/interests:export-prompt` (open) → `{"prompt": EXPORT_PROMPT}`; `POST /v1/users/{id}/interests:import {text}` → `{"items": [...]}` (422 on missing header).

- [ ] **Step 1: Write the failing tests**

```python
def test_parse_interests():
    text = "```\nTELLME-INTERESTS v1\nCompanies: Nvidia; TSMC ; nvidia;\nlocations: Malaysia\n\nfoo: bar\ntopics: chips\n```"
    assert parse_interests(text) == {"companies": ["Nvidia", "TSMC"], "locations": ["Malaysia"], "topics": ["chips"]}

def test_parse_requires_header():
    with pytest.raises(ValueError):
        parse_interests("companies: Nvidia")
```

DB test: importing `companies: Nvidia; NewCo` / `locations: Malaysia; Atlantis` / `topics: interest rates` with Nvidia already followed → statuses `already, added, added, not_matched, added`, and `GET .../subscriptions` lists NewCo, MY and the rates keyword. Missing header → 422.

- [ ] **Step 2: Run to verify they fail** — `uv run pytest tests/unit/test_interest_import.py tests/db/test_interests.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run to verify they pass.** Expected: PASS.
- [ ] **Step 5: Commit** `"Interest export prompt and import"`.

---

### Task 5: Today endpoint

**Files:**
- Create: `apps/back/app/db/today.py`
- Modify: `apps/back/app/api/v1/users.py`, `apps/back/app/schemas/response.py`
- Test: `apps/back/tests/db/test_today.py`

**Interfaces:**
- Consumes: `learned_topics` (Task 3); the matching rules of `retrieve.list_feed_events` (keyword subtree, country covers subdivisions).
- Produces:
  - `user_topic_weights(cursor, user_id, half_life_days, learned_limit) -> list[dict]` — `{topic_type, topic_key, label, how: "pinned"|"learned", weight}` using the exact weights in Global Constraints; a topic both pinned and learned appears once as pinned.
  - `list_today_events(cursor, user_id, since: datetime, limit: int, half_life_days: float, learned_limit: int, exclude_delivered_channel: Optional[str] = None) -> list[tuple[Event, float, list[dict]]]` — `(event, rank, matched_by)`; filters listable events with `last_updated >= since`; `exclude_delivered_channel="email"` drops events with a completed delivery for that user/channel (used by Task 10). A user's maximum learned score is computed safely; with no learned topics, learned weights are absent and pinned matching still works.
  - `GET /v1/users/{id}/today?since=` (default now − 24 h) → `TodayResponse {events: [TodayEventShow]}` where `TodayEventShow = StoredEventShow + rank: float + matched_by: [{type, label, how}]`.

- [ ] **Step 1: Write the failing tests**

Fixture: user follows company Nvidia; learned location `US-TX` score 2 and keyword `economy` score 1; events A (Nvidia, importance 0.2), B (US-TX, 0.9), C (economy, 0.5), D (nothing matching), E (Nvidia, `last_updated` 2 days ago).

```python
def test_today_ranks_pinned_and_learned(api, today_fixture):
    events = api.get(f"/v1/users/{uid}/today", headers=h).json()["events"]
    assert [e["title"] for e in events] == ["B", "A", "C"]  # B: 0.7*1*(1.4)=0.98; A: 1*(0.7)=0.7; C: 0.35*1.0=0.35
    assert events[0]["matched_by"] == [{"type": "location", "label": "Texas", "how": "learned"}]

def test_today_empty_for_user_without_interests(api, bare_user):
    assert api.get(f"/v1/users/{bare_uid}/today", headers=bare_h).json() == {"events": []}
```

Also: a `since` two days back includes E; another user's id is 403.

- [ ] **Step 2: Run to verify they fail** — `uv run pytest tests/db/test_today.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** with one set-based SQL query (or a small bounded pair if the existing retrieval API requires it): derive user weights, match using the same subtree/country rules as `list_feed_events`, sum matching weights, apply `relevance * (0.5 + COALESCE(importance, 0))`, and order by rank then recency. Return no rows when the user has no interests; guard the learned-score normalization against an empty/zero maximum.
- [ ] **Step 4: Run to verify they pass.** Expected: PASS.
- [ ] **Step 5: Commit** `"Today: ranked events from pinned and learned interests"`.

---

### Task 6: Chat storage and conversation refs

**Files:**
- Create: `apps/back/app/db/chat.py`, `apps/back/app/chat/__init__.py`, `apps/back/app/chat/refs.py`
- Test: `apps/back/tests/db/test_chat_store.py`

**Interfaces:**
- Produces (`app/db/chat.py`): `create_conversation(cursor, user_id, title: str) -> dict`; `list_conversations(cursor, user_id) -> list[dict]`; `get_conversation(cursor, user_id, conversation_id) -> Optional[dict]` (None for another user's); `delete_conversation(cursor, user_id, conversation_id) -> bool`; `append_message(cursor, conversation_id, role, content, tool_calls=None, tool_call_id=None, job_id=None) -> dict` (also bumps `updated_at`); `recent_messages(cursor, conversation_id, limit: int) -> list[dict]` (oldest first, last `limit`, trimming to complete assistant tool-call/tool-result groups); `pending_job(cursor, conversation_id) -> Optional[dict]` (latest associated job only while queued/running). Persist the association between a chat build and its conversation explicitly (for example, a nullable `conversation_id` on `build_jobs` or an unambiguous job-to-conversation relation); do not infer it from a message `job_id` field unless that field is actually populated by the submit path.
- Produces (`app/chat/refs.py`): `class ConversationRefs` — `__init__(cursor, conversation_id)`; `ref(kind: Literal["event","article","job"], target_id: UUID) -> str` (existing or next `E_n`/`A_n`/`J_n`, inserted in `chat_refs`); `resolve(ref: str) -> Optional[tuple[str, UUID]]`.

- [ ] **Step 1: Write the failing tests**

```python
def test_refs_are_stable_per_conversation(app_db, conv_a, conv_b, event_id):
    with app_db.connect() as conn:
        a = ConversationRefs(conn.cursor(), conv_a)
        assert a.ref("event", event_id) == "E_1" and a.ref("event", event_id) == "E_1"
        assert ConversationRefs(conn.cursor(), conv_a).resolve("E_1") == ("event", event_id)
        assert ConversationRefs(conn.cursor(), conv_b).resolve("E_1") is None
```

Plus: `get_conversation` with another user's id is `None`; `recent_messages(limit=3)` after 5 messages returns the last 3 oldest first; deleting the user cascades conversations, messages and refs.

- [ ] **Step 2: Run to verify they fail** — `uv run pytest tests/db/test_chat_store.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run to verify they pass.** Expected: PASS.
- [ ] **Step 5: Commit** `"Chat storage and per-conversation refs"`.

---

### Task 7: Chat tools

**Files:**
- Create: `apps/back/app/chat/tools.py`, `apps/back/app/db/search.py`
- Test: `apps/back/tests/db/test_chat_tools.py`

**Interfaces:**
- Consumes: `ConversationRefs` (Task 6); `resolve_*` (Task 3); `import_interests` (Task 4); `retrieve.list_recent_events` filters; `embed_texts`.
- Produces (`app/db/search.py`): `search_events(cursor, vector: list[float], limit, since=None, until=None, location=None, company_id=None, keyword=None) -> list[Event]` (listable events, `ORDER BY embedding <=> %s::vector`, entities loaded); `search_articles(cursor, vector, limit, since=None) -> list[dict]` (title, source, published_at, link, snippet, event_id).
- Produces (`app/chat/tools.py`):
  - `@dataclass ChatContext`: `db`, `user_id: UUID`, `conversation_id: UUID`, `settings`, `embedding_model`, `jobs` (JobRunner-like with `submit(request, user_id, source)`), `logger`; field `cited: list[str]` (refs returned to the model this turn) and `started_job: Optional[UUID]`.
  - `make_tools(ctx: ChatContext) -> list[BaseTool]` — LangChain `@tool` functions named exactly `search_events`, `get_event`, `search_articles`, `follow`, `unfollow`, `start_news_search`, `import_interests`, arguments as spec §3, each returning a JSON string. Each opens its own `ctx.db.connection()`. Errors return `{"error": "..."}`, never raise. `limit` clamped to 1..10. Event JSON: `{ref, title, summary (≤600 chars), start, end, importance, locations: [names], companies: [names]}`; article JSON: `{ref, title, source, date, link, snippet, event_ref}`; no UUID anywhere.
  - `start_news_search` is implemented in Task 8; here it returns `{"error": "not available"}`.
  - `follow`/`unfollow(type: "keyword"|"location"|"company", name: str)` → `{"ok": true, "label": ...}` or `{"error": "no match for ..."}`; successful follow also records nothing in learned scores.

- [ ] **Step 1: Write the failing tests**

```python
UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-")

def test_search_events_returns_refs_only(chat_ctx, stored_events):
    out = json.loads(tool(chat_ctx, "search_events").invoke({"query": "nvidia chips"}))
    assert out["events"][0]["ref"] == "E_1" and not UUID_RE.search(json.dumps(out))

def test_unknown_ref_is_an_error_not_a_crash(chat_ctx):
    assert json.loads(tool(chat_ctx, "get_event").invoke({"ref": "E_99"})) == {"error": "unknown ref E_99"}

def test_follow_company_by_name(chat_ctx):
    assert json.loads(tool(chat_ctx, "follow").invoke({"type": "company", "name": "Anthropic"}))["ok"]
```

Plus: `search_events` with `company="Nvidia"` only returns Nvidia events; `get_event` on a ref from another conversation is the unknown-ref error; `import_interests` returns the Task 4 item list.

- [ ] **Step 2: Run to verify they fail** — `uv run pytest tests/db/test_chat_tools.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** Use `tests/pipeline/fakes.FakeEmbeddings` in tests; in code embed via `embed_texts([query], ctx.embedding_model)[0]`.
- [ ] **Step 4: Run to verify they pass.** Expected: PASS.
- [ ] **Step 5: Commit** `"Chat tools over stored events and articles"`.

---

### Task 8: Chat agent, conversation API, live builds and their follow-up

**Files:**
- Create: `apps/back/app/chat/agent.py`, `apps/back/app/api/v1/chat.py`, `apps/back/app/llm/prompts/chat_agent/v1.1.0.txt` + `CHANGELOG.md`, `apps/back/app/llm/prompts/chat_judger/v1.0.0.txt` + `CHANGELOG.md`
- Modify: `apps/back/app/chat/tools.py` (`start_news_search`), `apps/back/app/core/jobs.py` (source + completion callbacks), `apps/back/app/api/v1/router.py`, `apps/back/app/main.py` (wire the callback), `apps/back/tests/unit/prompt_hashes.json`, `apps/back/app/core/config.py` (`_PROMPT_DIRS`)
- Test: `apps/back/tests/db/test_chat_api.py`, `apps/back/tests/db/test_jobs.py`, `apps/back/tests/chat_fakes.py`

**Interfaces:**
- Consumes: Tasks 6–7.
- Produces:
  - `JobStore.submit(request, user_id=None, source: str = "api")`, `JobRunner.submit(request, user_id=None, source="api")`; `JobStore.count_recent(user_id, source, hours: int) -> int`; `JobRunner.on_finished: list[Callable[[dict], None]]` called with the job row after `succeed` or `fail` (exceptions logged, never re-raised). Dedup by request hash still applies across sources.
  - `run_turn(ctx: ChatContext, user_text: Optional[str], tool_note: Optional[str] = None, background_tasks: BackgroundTasks) -> dict` in `app/chat/agent.py` — loads `recent_messages(CHAT_HISTORY_MESSAGES)`, builds `create_agent(model=get_llm_client(...CHAT_AGENT_*), tools=make_tools(ctx), system_prompt=get_prompt("chat_agent", version))`, invokes with `recursion_limit` derived from `CHAT_MAX_TOOL_CALLS` (2 × calls + 1), Langfuse callback, stores the user message, each tool call/result and the final assistant message, queues `chat_judger` via `llm.evaluation.llm_judger.score_agent_output` in `background_tasks` (score ref = conversation ref + turn number), returns `{"message": <assistant dict>, "cited_events": [{ref, id, title, start, end}], "pending_job": Optional[{job_id, status}]}`. `cited_events` = refs of kind event that appear in the reply text and resolve in this conversation.
  - `handle_chat_job_finished(job: dict)` registered on `on_finished` for `source == "chat"`: finds the conversation through the explicit job/conversation association from Task 6, runs `run_turn(..., user_text=None, tool_note="J_n finished: N events" | "J_n failed: <error>")` on a bounded background executor, and records handler errors without changing the completed build status. A restarted process may not deliver the conversational follow-up; `pending_job` must still stop polling for terminal job states.
  - Routes (all `OWN`): `POST /v1/users/{id}/conversations {title?}` → 201 conversation; `GET .../conversations`; `GET .../conversations/{cid}` → `{conversation, messages (user + assistant only), pending_job}`; `POST .../conversations/{cid}/messages {content: 1..4000 chars}` → `run_turn` result; `DELETE .../conversations/{cid}` → 204. Unknown or foreign `cid` → 404.
  - `start_news_search(queries: list[str] (1..CHAT_BUILD_MAX_QUERIES), time_range: "pd"|"pw")`: refuses with `{"error": "daily limit reached ..."}` when `count_recent(user, "chat", 24) >= CHAT_BUILDS_PER_USER_PER_DAY`; otherwise submits `EventRequest(language=user_language or "en")` with `source="chat"`, sets `ctx.started_job`, records the job's ref, returns `{"job": "J_n", "status": ...}`.
  - `tests/chat_fakes.py`: `ScriptedChatModel(GenericFakeChatModel)` whose `bind_tools` returns `self` and which plays a list of `AIMessage`s (with `tool_calls`) in order, recording the messages it received.
- Prompt `chat_agent/v1.1.0.txt` rules: answer only from tool results; cite events as `E_n`; search before saying nothing is stored; call `start_news_search` only when searches found nothing relevant, and tell the user it takes about 2 minutes; call `follow`/`unfollow` only on an explicit request; a pasted `TELLME-INTERESTS v1` block goes to `import_interests`; never invent refs. `chat_judger/v1.0.0.txt` returns a single number 0–1 (the existing `parse_single_score` contract).

- [ ] **Step 1: Write the failing tests**

```python
def test_turn_searches_and_cites(chat_api, scripted):  # scripted: search_events call, then "Nvidia raised guidance (E_1)."
    r = chat_api.post(f"/v1/users/{uid}/conversations/{cid}/messages", json={"content": "nvidia news?"}, headers=h)
    body = r.json()
    assert r.status_code == 200 and body["cited_events"][0]["title"] == "CA chips"
    assert not UUID_RE.search(json.dumps(scripted.received))  # hard constraint: nothing the model saw has a UUID

def test_invented_ref_is_dropped(chat_api, scripted_reply_e99):
    assert post_message(...).json()["cited_events"] == []

def test_live_build_limit(chat_api, scripted_build):  # settings CHAT_BUILDS_PER_USER_PER_DAY=1
    first, second = post_message("tsmc arizona"), post_message("tsmc again")
    assert first.json()["pending_job"]["status"] == "queued"
    assert "daily limit" in last_tool_result(second)

def test_follow_up_after_build(chat_api, scripted_followup, job_runner):
    finish_job(job_runner, succeeded=True)          # calls on_finished
    msgs = chat_api.get(f".../conversations/{cid}", headers=h).json()
    assert msgs["pending_job"] is None and msgs["messages"][-1]["role"] == "assistant"

def test_failed_build_leaves_a_note(...):  # job fails → last assistant message mentions it; pending_job None
```

`test_jobs.py`: `submit(..., source="chat")` stores `source`; `count_recent` counts only that user's and source's jobs in the window; an `on_finished` callback that raises does not change the job's status. Plus foreign `cid` → 404; judger queued in background tasks, not run (assert the patched `score_agent_output` was not called before the response, as `tests/pipeline` does for build judgers). Prompt hash test passes after adding the four hashes.

- [ ] **Step 2: Run to verify they fail** — `uv run pytest tests/db/test_chat_api.py tests/db/test_jobs.py tests/unit/test_prompt_versions.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** Patch point for tests: `app.chat.agent.get_llm_client` (same convention as `app.llm.agent_runner`).
- [ ] **Step 4: Run to verify they pass**, then the full suite `uv run pytest` and `uv run ruff check app tests tools`. Expected: PASS.
- [ ] **Step 5: Commit** `"Chat agent with tools, conversations API and live builds"`; `CLAUDE.md` gets a "Chat" paragraph; `context.md` testing layout lists `tests/chat_fakes.py`.

---

### Task 9: Silent interest extraction from chat

**Files:**
- Create: `apps/back/app/chat/extract.py`, `apps/back/app/llm/outputs/chat_interest.py`, `apps/back/app/llm/prompts/chat_interest_agent/v1.0.0.txt` + `CHANGELOG.md`, `apps/back/app/llm/prompts/chat_interest_judger/v1.0.0.txt` + `CHANGELOG.md`
- Modify: `apps/back/app/llm/agent_runner.py` (`PipelineSteps` gets `chat_interest`), `apps/back/app/chat/agent.py` (queue extraction), `apps/back/tests/pipeline/fakes.py` (`_respond` for the schema), `apps/back/tests/unit/prompt_hashes.json`, `apps/back/app/core/config.py` (`_PROMPT_DIRS`), `apps/back/tools/baseline.py` (`STEPS` entry only if the harness iterates all `PipelineSteps`; otherwise leave it)
- Test: `apps/back/tests/db/test_chat_extract.py`

**Interfaces:**
- Consumes: `run_agent` (`app/llm/agent_runner.py`), `add_signals`, `resolve_*`.
- Produces: `ChatInterestResult(BaseModel)`: `companies: list[str] = []`, `locations: list[str] = []` (ISO codes), `topics: list[str] = []`, each ≤ 10 items; `extract_and_record(db, settings, embedding_model, user_id, user_text: str, previous_assistant: Optional[str], logger) -> list[Topic]` — one `run_agent("chat_interest", ...)` call, resolves (companies created when new), `add_signals(weight=INTEREST_W_CHAT)`, returns the topics recorded. `run_turn` queues it in `background_tasks` after the reply is stored; any exception is logged, never surfaced.

- [ ] **Step 1: Write the failing tests**

```python
def test_extraction_records_learned_topics(app_db, fake_llm, ...):  # fake answers companies ["Nvidia"], locations ["MY"], topics ["interest rates"]
    topics = extract_and_record(db, settings, FakeEmbeddings(), uid, "what's nvidia doing in malaysia?", None, log)
    assert {t[0] for t in topics} == {"company", "location", "keyword"}
    assert learned_topics(cur, uid, 30)[0]["score"] == pytest.approx(1.0)

def test_reply_is_returned_before_extraction(chat_api, ...):
    # the extraction function is patched to record calls; after POST .../messages it is queued, not yet called
```

Plus: a fake answer with an unknown ISO code records nothing for it and does not raise.

- [ ] **Step 2: Run to verify they fail** — `uv run pytest tests/db/test_chat_extract.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run to verify they pass**, plus `uv run pytest tests/unit tests/pipeline`. Expected: PASS.
- [ ] **Step 5: Commit** `"Learn interests from chat messages in the background"`.

---

### Task 10: Daily digest: shared build, email delivery, DAG

**Files:**
- Create: `apps/back/app/core/digest.py`, `apps/back/app/core/mailer.py`, `apps/back/app/api/v1/digests.py`, `apps/dags/daily_digest.py`
- Modify: `apps/back/app/api/v1/router.py`, `apps/back/app/main.py` (register digest `on_finished`), `apps/dags/.env.example` (`TELLME_DIGEST_URL`, `TELLME_DIGEST_TOKEN`), `apps/dags/docker-compose.yaml` (pass those two vars)
- Test: `apps/back/tests/db/test_digest.py`, `apps/back/tests/unit/test_mailer.py`

**Interfaces:**
- Consumes: `user_topic_weights`, `list_today_events(exclude_delivered_channel="email")` (Task 5); `JobRunner.submit(source="digest")`, `on_finished` (Task 8).
- Produces:
  - `digest_queries(cursor, settings) -> list[str]` — sum of each topic's weight across users (pinned + top `DIGEST_LEARNED_TOPICS_PER_USER` learned per user), sorted by total desc then label, query text as `db_users.subscription_queries` builds it (company name; `<subdivision>, <country>`; country name; keyword label), case-insensitively deduplicated, cut at `DIGEST_MAX_QUERIES`. Users with no topics contribute nothing.
  - `start_digest(db, jobs, settings) -> dict` — inserts `digest_runs` (`status='running'`, `queries`), submits the job, stores `job_id`; empty query list → run `succeeded` with no job and no emails.
  - `deliver_digest(db, settings, run_id, mailer, logger) -> dict` — for each user with `email`, select current eligible Today items from a documented rolling 24-hour window, excluding completed or actively claimed deliveries. Claim each `(user_id,event_id,channel)` with a unique constraint and short lease before sending; send outside the DB transaction; mark claims sent after SMTP accepts the message, and release claims on a definite send failure. Do not hold a DB transaction open during SMTP. Per-user failures are logged and counted; returns `{"users": n, "emails": m, "failed": k}`. An expired claim after a process crash may be retried, so delivery is at-least-once across that failure window; the unique key guarantees no duplicate after a recorded success. Run status reflects build/delivery completion separately (e.g. `build_status`, `delivery_status` or a delivery error/count field), so partial email failures do not erase the successful build result.
  - `Mailer` protocol `send(to: str, subject: str, text: str, html: str) -> None`; `SmtpMailer(settings)` (stdlib `smtplib`, STARTTLS when set); `mailer_from_settings(settings) -> Optional[Mailer]` (`None` when `SMTP_HOST` or `SMTP_FROM` unset → deliveries skipped, logged). `render_digest(user: dict, items) -> tuple[str, str, str]` (subject, text, html; each event: title, date range, importance, summary, "why: " + matched_by labels).
  - Routes: `POST /v1/digests:run` → 202 `{digest_id, job_id, status}`; `GET /v1/digests/{id}` → run row incl. build status, delivery status/counts, and terminal timestamp. Bearer must equal `DIGEST_SERVICE_TOKEN` (`secrets.compare_digest`); unset → 503, wrong/missing → 401. A repeated POST while a digest run is active must return/reuse that run rather than start a second shared build.
  - `apps/dags/daily_digest.py`: daily schedule after `build_events_daily` (e.g. one hour later), task 1 POSTs `TELLME_DIGEST_URL` with the token, task 2 polls `GET /v1/digests/{id}` every 30 s up to 2700 s, fails the task on `failed`.

- [ ] **Step 1: Write the failing tests**

```python
def test_digest_queries_merge_users(app_db, two_users):  # both follow Nvidia; u1 learned Texas; u2 nothing else
    assert digest_queries(cur, settings) == ["Nvidia", "Texas, United States"]

def test_delivery_never_repeats(app_db, user_with_email, fake_mailer, events_matching):
    deliver_digest(db, settings, run_id, fake_mailer, log)
    deliver_digest(db, settings, run_id, fake_mailer, log)       # same day re-run
    touch_event_last_updated(events_matching[0])                  # story updated after sending
    deliver_digest(db, settings, run_id, fake_mailer, log)
    assert len(fake_mailer.sent) == 1

def test_users_without_email_or_topics_get_nothing(...): assert fake_mailer.sent == []
def test_mailer_failure_for_one_user_does_not_stop_others(...): assert result == {"users": 2, "emails": 1, "failed": 1}
def test_digest_route_auth(api): assert unset → 503, wrong → 401, right → 202
```

`test_mailer.py`: `render_digest` text contains each title and "why: Nvidia"; `mailer_from_settings(Settings(_env_file=None))` is `None`.

- [ ] **Step 2: Run to verify they fail** — `uv run pytest tests/db/test_digest.py tests/unit/test_mailer.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** The digest `on_finished` handler matches by `job_id`, records build success/failure, and schedules delivery only after a successful build. Use a bounded background executor suitable for blocking SMTP (not the event loop); log and persist handler failures so polling reaches a terminal state. Process each user's claim/send/result independently.
- [ ] **Step 4: Run to verify they pass**, then full `uv run pytest` and ruff. Expected: PASS. Parse-check the DAG: `python -c "import ast,sys; ast.parse(open('apps/dags/daily_digest.py').read())"`.
- [ ] **Step 5: Commit** `"Daily digest: shared build, email delivery and DAG"`; `CLAUDE.md` (Digest paragraph, Airflow), `context.md` (Runtime: SMTP, digest token, DAG).

---

### Task 11: UI: onboarding, email, Today, interests import

**Files:**
- Modify: `apps/web/gradio-ui/src/gradio_ui/client.py`, `views.py`, `app.py`, `apps/web/gradio-ui/README.md`
- Test: `apps/web/gradio-ui/tests/test_ui.py`

**Interfaces:**
- Consumes: routes from Tasks 2–5.
- Produces (client): `complete_onboarding(token, user_id) -> dict`; `get_today(token, user_id, since: Optional[str] = None) -> list[dict]`; `get_interests(token, user_id) -> dict`; `forget_interest(token, user_id, topic_type, topic_key) -> None`; `export_prompt() -> str`; `import_interests(token, user_id, text) -> list[dict]`; `signup(..., email: Optional[str] = None)`; `list_events`/`get_event` accept `token: Optional[str] = None` and send it when set.
- Produces (views): `today_rows(events) -> list[list]` (title, when, importance, rank 2 dp, why), `import_report_markdown(items) -> str`, `interests_markdown(interests) -> str` (pinned and learned, learned with score 1 dp).
- UI: sign-up gets an optional Email field; Account edits it. While `user.onboarded_at` is null, only an "Interests" step is visible (existing follow pickers + import box + "Done" → `complete_onboarding`; shows the API's 422 text). "Today" tab replaces "My feed". "My subscriptions" becomes "My interests": pinned follows as before, learned list with a Forget control, the export prompt in a copyable `gr.Code`, and the import box. Events tab passes the session token when logged in.

- [ ] **Step 1: Write the failing tests** (MockTransport, as the existing tests): client sends `Authorization` on `list_events` only when a token is given; `today_rows` formats one event to `["B", "…", "0.90", "0.98", "Texas (learned)"]`; `import_report_markdown` lists `not_matched` items; `build_ui` constructs with a not-onboarded session.
- [ ] **Step 2: Run to verify they fail** — `cd apps/web/gradio-ui && uv run pytest -v`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run to verify they pass.** Expected: PASS.
- [ ] **Step 5: Commit** `"UI: onboarding, email, Today and interests"`.

---

### Task 12: UI: Chat tab

**Files:**
- Modify: `apps/web/gradio-ui/src/gradio_ui/client.py`, `views.py`, `app.py`, `README.md`
- Test: `apps/web/gradio-ui/tests/test_ui.py`

**Interfaces:**
- Consumes: Task 8 routes.
- Produces (client): `create_conversation(token, user_id, title: Optional[str] = None) -> dict`; `list_conversations(token, user_id) -> list[dict]`; `get_conversation(token, user_id, cid) -> dict`; `send_message(token, user_id, cid, content) -> dict` (timeout 180 s); `delete_conversation(token, user_id, cid) -> None`.
- Produces (views): `chat_history(messages) -> list[dict]` (Gradio `type="messages"` dicts, user/assistant only); `link_refs(text, cited_events) -> str` (replaces each `E_n` with the event title in bold plus its date; unknown refs left as is).
- UI: Chat tab (logged in and onboarded): conversation dropdown + New + Delete, `gr.Chatbot(type="messages")`, textbox, a "Cited events" table whose row select shows `event_markdown` detail; while `pending_job` is set a `gr.Timer(3)` polls `get_conversation` and stops when it is `None`.

- [ ] **Step 1: Write the failing tests**: `link_refs("See E_1 and E_9", [{"ref": "E_1", "title": "CA chips", "start": "2026-12-11T09:00:00+00:00", ...}])` → `"See **CA chips** (2026-12-11) and E_9"`; `chat_history` drops tool messages; `send_message` posts `{"content": ...}` with the token; `build_ui` constructs.
- [ ] **Step 2: Run to verify they fail.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run to verify they pass**, then a manual check with `uv run tellme` + `uv run gradio-ui`: sign up, onboard with 3 follows, ask the chat about a stored topic (cited events listed), ask about something absent (one live build starts, `pd`, one query; the follow-up reply appears), Today shows ranked events. Live build calls paid APIs: one run only.
- [ ] **Step 5: Commit** `"UI: Chat tab"`.

---

## Verification (end to end)

1. `cd apps/back && uv run migrate && uv run pytest && uv run ruff check app tests tools` — all pass.
2. `cd apps/web/gradio-ui && uv run pytest` — all pass.
3. Manual run (Task 12 Step 4), then `curl -X POST http://127.0.0.1:8000/v1/digests:run -H "Authorization: Bearer $DIGEST_SERVICE_TOKEN"` once, poll `GET /v1/digests/<id>` to `succeeded`; with SMTP set, one email arrives; a second run sends none.
4. Langfuse: a chat turn shows its tool calls in one trace, with `overall_score` from `chat_judger` arriving after the reply.
