# Locations, companies and user subscriptions

## Context

Today an event only carries IPTC keywords. `users` and `user_keywords` exist in `init.sql` but nothing uses them: there is no user API, so nobody can record an interest. The owner wants:
- events tagged with where they happen (country + state/province), so events can later be pushed to users in or following that area;
- events tagged with the companies involved, so users can follow e.g. Anthropic or Nvidia;
- user subscriptions to keywords, locations and companies, a feed that a later push job can call, searches built from subscriptions, and location/company filters in the API and UI.

Decisions taken with the owner: extraction goes into a **new summary prompt version** (no extra LLM call); locations are **ISO 3166-1 countries + ISO 3166-2 subdivisions**; companies are an **open list with aliases**; scope = subscription tables + API, a feed endpoint, a subscription-driven search job, and filters + UI. Delivering pushes (email/web push) is out of scope.

Hard constraints: all kept. The LLM sees ISO codes and company names, never UUIDs. Existing prompt files stay untouched (new `v1.1.0` agent / `v3.1.0` judger). Judgers are unchanged in when they run. The `/v1/events:build` request/response is unchanged (entities appear only on stored-event shapes). Settings fall back as before.

## 0. Save this plan

First step after approval: copy this plan to `.agent/plans/2026-12-12-locations-companies-subscriptions.md` (CLAUDE.md: saved plans go in `.agent/plans/`). Nothing else is implemented until the owner says to proceed.

## 1. Schema: migration `sql/migrations/004_locations_companies_subscriptions.sql`

- `locations(code TEXT PK -- 'US', 'US-CA'; name TEXT NOT NULL; kind TEXT CHECK IN ('country','subdivision'); country_code TEXT NOT NULL; parent_code TEXT REFERENCES locations(code); subdivision_type TEXT)`; index on `country_code`.
- `companies(id UUID PK DEFAULT uuidv7(); name TEXT NOT NULL; normalized_name TEXT NOT NULL UNIQUE; aliases TEXT[] NOT NULL DEFAULT '{}'; normalized_aliases TEXT[] NOT NULL DEFAULT '{}' (GIN index); ticker TEXT; created_at, last_updated)`. Alias normalization must not silently attach one normalized alias to multiple companies: canonical-name matches take precedence, and an alias already owned by another company is rejected and logged. When registering a canonical name, check that it is not already another company's alias. Perform the ownership check and update in one transaction; add tests for both collision directions and concurrent upserts.
- `event_locations(event_id → events CASCADE, location_code → locations, PK both)`, index on `location_code`.
- `event_companies(event_id → events CASCADE, company_id → companies CASCADE, PK both)`, index on `company_id`.
- `user_locations(user_id → users CASCADE, location_code → locations, created_at, PK both)` and `user_companies(user_id, company_id, created_at, PK both)`. `user_keywords` already exists.
- Add the new tables to `app/db/schema.py:TABLE_NAMES` and to `tests/db/test_migrations.py`. The app-user default privileges (`sql/roles/app_user.sql`) already cover tables that migrations create.

## 2. Reference data and company identity

- `uv run init-locations` (new `app/db/init_locations_table.py`, script in `pyproject.toml`): an idempotent upsert of the ISO 3166-1/3166-2 list from `pycountry` (new dependency). Subdivision `parent_code` is the country. Nested subdivisions (e.g. GB regions) are flattened to their country for v1. This joins the first-run order after `init-keywords`.
- `app/domain/companies.py`: `normalize_company_name()` lowercases, folds accents and punctuation, and strips legal suffixes (inc, corp, corporation, co, ltd, llc, plc, ag, sa, gmbh, holdings). `db/insert_record.upsert_company(cursor, name, aliases, ticker)` first matches an exact `normalized_name`, then resolves a unique alias match. If multiple rows match, fail clearly rather than choosing an arbitrary company. Alias and canonical-name ownership checks are transactional (see the schema rule above); an existing row gains only unclaimed aliases, and a name with no match inserts a new row. Define and test ticker conflict behavior (preserve an existing ticker unless it is empty).
- Domain: add `Location` and `Company` dataclasses to `app/domain/entities.py`, and `Event.locations: dict[str, Location]` and `Event.companies: dict[UUID, Company]`.

## 3. Pipeline: summary step extracts entities

- New prompts `app/llm/prompts/event_summary_agent/v1.1.0.txt` (copy of v1.0.0 plus the entity sections) and `CHANGELOG.md` (the directory has none yet); `event_summary_judger/v3.1.0.txt` (v3.0.0 plus accuracy of the entities) with a CHANGELOG entry. Add both hashes to `tests/unit/prompt_hashes.json`. `"latest"` picks them up.
  - Input `event` gains `current_locations` (`[{country_code, subdivision_code, name}]`) and `current_companies` (`[{name}]`).
  - The output returns the **complete updated lists**:
    - `locations`: where the event happens or directly affects, not where the outlet is based. City-level places are rolled up to their state.
    - `companies`: companies that are actors or the subject of the event, under their common canonical name, with optional `aliases` and `ticker`.
- `app/llm/outputs/event_summary_result.py`: optional `locations: list[EventLocation] | None = None` and `companies: list[EventCompany] | None = None`. `None` means the prompt did not return them (v1.0.0), and stored entities are then left alone.
- `app/llm/summary.py`: `event_input()` adds the current lists, so each batch carries the previous batch's lists, as the summary already does. The final batch's lists win. In the existing write transaction, if the lists are not `None`:
  1. Validate codes with one `SELECT code FROM locations WHERE code = ANY(%s)`. An unknown subdivision falls back to its country, and an unknown country is dropped and logged (same pattern as invented refs).
  2. Upsert the companies.
  3. Replace the event's `event_locations` / `event_companies` rows. New helpers go in `db/insert_record.py` / `db/update_record.py`.
- `core/pipeline.load_context`: load the current locations and companies of existing events (a batched `= ANY(%s)` helper in `db/retrieve.py`, called beside `get_event_keywords`).
- `tests/pipeline/fakes._respond`: the summary answer includes a location and a company drawn from the input.

## 4. API

- **Stored events**: `StoredEventShow` gains `locations: list[LocationShow{code,name,kind}]` and `companies: list[CompanyShow{id,name}]`. `retrieve._events_with_details` loads them. `EventShow` and the build/job response stay unchanged.
- **`GET /v1/events`** gains these filters:
  - `location`: an ISO code. A country code includes its subdivisions.
  - `company`: a name, resolved through `normalize_company_name` and the alias match.
  - These AND with the existing filters. Unknown codes or unresolved company names return 422; a known location/company with no matching events returns an empty list. A country location filter includes its own country-level events as well as events in its subdivisions.
- **New read endpoints**:
  - `GET /v1/locations?used=` returns codes with event counts (a country counts its subdivisions' events). Define `used` as an optional boolean defaulting to false; when true, return only locations with at least one listable event. Count distinct events so an event tagged with both a country and one of its subdivisions is not counted twice for the country.
  - `GET /v1/companies?query=&used=` returns companies with event counts. Define `used` as an optional boolean defaulting to false; when true, return only companies attached to at least one listable event.
- **Users** (`app/api/v1/users.py`, currently empty; wire it into `router.py`):
  - `POST /v1/users {username, country_code?, user_language?}`, and `GET` / `PATCH` / `DELETE /v1/users/{id}`.
  - `GET /v1/users/{id}/subscriptions` returns keywords, locations and companies.
  - `PUT|DELETE /v1/users/{id}/keywords/{source_id}`, with an optional `interest_level`.
  - `PUT|DELETE /v1/users/{id}/locations/{code}`.
  - `PUT /v1/users/{id}/companies {name}` upserts the company, so users can follow one before any event mentions it. `DELETE /v1/users/{id}/companies/{company_id}` removes the subscription.
  - No auth is acceptable only while the API is restricted to loopback access. The current standalone server binds to `0.0.0.0`; change standalone launch to bind to `127.0.0.1`, and publish the Docker API port on host loopback only (`127.0.0.1:8000:8000`). Verify both launch modes and document the boundary. If either mode must be reachable from another host, add authentication before exposing user and subscription endpoints.
  - Define invalid-input behavior: unknown user IDs return 404; invalid country/subdivision codes and unknown event-filter location/company values return 422; valid filters with no matching events return an empty list.
- **Feed** `GET /v1/users/{id}/feed?since&until&min_importance&limit&offset`: stored events that match any of the user's
  - keyword subscriptions, including the subtree (ltree `<@`);
  - location subscriptions (a country includes its subdivisions; a subdivision matches only itself);
  - company subscriptions.

  It is ordered like `/v1/events`. Each item is a `StoredEventShow` plus `matched_by: [{type, label}]`, with one entry per distinct matching subscription and stable ordering by type then label. Keyword labels use the keyword label, location labels use the subscribed location's display name, and company labels use the canonical company name.
  - The existing `user_event_interactions` primary key permits only one row per user/event, so it can record at most one send/interaction for that pair. Define push delivery as at-most-once per event and use that row for deduplication, or add a send-history table before claiming repeated delivery can be recorded.
- **Subscription search** `POST /v1/jobs:subscriptions {time_range, language}`:
  - It builds `query_list` from subscribed companies (by name) and subscribed locations (`"<subdivision>, <country>"` or the country name), most-subscribed first.
  - The list is capped by a new setting `SUBSCRIPTION_MAX_QUERIES` (default 20); validate the setting is between 1 and 20 because `EventRequest.query_list` has a hard maximum of 20. Deduplicate identical generated queries before applying the cap.
  - It submits a normal job through `app/core/jobs.py`, so the dedupe by request hash, the executor and the restart handling are reused. With no subscriptions it returns 422.
  - `EventRequest` is not changed, and the DAG is not touched.

## 5. Gradio UI (`apps/web/gradio-ui`)

- `client.py`: `list_locations`, `list_companies`, plus the `location` / `company` params on `list_events`.
- Events tab: a location dropdown (from `/v1/locations?used=true`, countries with their subdivisions indented) and a company dropdown (from `/v1/companies?used=true`). The detail view lists locations and companies (`views.py`).
- Tests: extend the `MockTransport` fakes.

## 6. Docs

- `CLAUDE.md`: commands (`init-locations`, first-run order), the summary step note, the new endpoints, DB tables.
- `.agent/context.md`: the `pycountry` dependency and the testing notes. Mark summary judger scores as not comparable before and after v1.1.0/v3.1.0. Document the loopback-only API boundary and the Docker port binding requirement.
- `.agent/decisions.md`: one entry covering the entity extraction in summary v1.1.0, ISO codes, company normalization, entities only on stored shapes, feed semantics and the subscription job.

## Known limits (stated in the decision entry)

- The 1,313 existing events get locations and companies only when a later build adds articles to them; there is no backfill (it would mean re-running summaries, which is paid).
- Company identity is by normalized name and aliases. Two spellings the LLM does not link stay separate companies until an alias is added.

## Verification

1. `uv run ruff check app tests tools`.
2. `uv run pytest tests/unit`:
   - normalization cases (`NVIDIA Corp.` → `nvidia`, `Anthropic PBC`);
   - output schema with and without entities;
   - prompt hash manifest;
   - the no-UUID guard still passes, since entity inputs are names and codes.
3. `uv run pytest` (Docker):
   - migration 004 tables;
   - `init-locations` idempotency on a tiny fixture;
   - company upsert and alias match;
   - a pipeline test checking that `event_locations` / `event_companies` rows are written, that an unknown subdivision falls back to its country, and that a second run replaces the lists;
   - API tests for users, subscriptions, the feed (`matched_by`, country covering a subdivision, keyword subtree), the `/v1/events` filters and `jobs:subscriptions` (pipeline faked).
4. UI: `uv run pytest` in `apps/web/gradio-ui`.
5. Manual check:
   - `uv run migrate`, `uv run init-locations`, `uv run tellme`;
   - create a user, subscribe to `US-CA`, `MY` and the company `Nvidia`;
   - one build via `POST /v1/jobs:subscriptions {"time_range":"pd","language":"en"}`, which is paid, so run it once;
   - check `GET /v1/users/{id}/feed` and the UI filters.
6. Ask the owner to run `uv run baseline run --sample daily-2026-12-11 --runs 3` (paid) as B4. Compare summary tokens and latency with B3, and record it in the eval history, noting that summary judger scores changed version.
