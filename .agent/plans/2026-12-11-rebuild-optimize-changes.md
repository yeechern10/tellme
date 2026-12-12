# Rebuild and optimize: changes on `worktree-rebuild-optimize`

Outcome of the plan in `2026-12-11-rebuild-optimize.md`. Branched from `main` at `ab6a238`; 25 commits, 124 files, +9.5k / −3.4k lines (up to `1e3ac31`). Not merged or pushed. Design reasons are in `.agent/decisions.md`; measured numbers in `.agent/context.md` ("Eval history").

## By phase

| Phase | Commits | What changed |
|---|---|---|
| 0: safety net | `f590633`, `7df02ff`, `3ecdbef`, `f266013`, `8fe766a` | pytest (unit / db / pipeline, testcontainers pgvector), ruff, backend CI, `uv run migrate` with `sql/migrations/`, characterization tests, hard-constraint guard tests, baseline replay harness (`uv run baseline`) |
| B0 | `10b48c9`, `6735d2d` | Baseline on the recorded DAG sample: 377 s per build; `baseline compare` |
| 1: correctness | `9139c43` | DB helpers raise instead of returning None; upserts; invented refs skipped; summary gets the JSON its prompt documents; no re-fetch of stored articles; nullable article fields in the response; keyword re-parent cascade (migration 001) |
| 2: structure | `d92f3cf`, `47f62d1`, `6952611` | Dead code removed; one agent runner (`run_agent`, `PipelineSteps`); one module per step; pipeline as stages over `PipelineState`; refs in `RefMap`s |
| 3: DB | `e35c2e6` | Connection pool, one connection per unit of work, pgvector adapter, HNSW-backed similarity search, batched lookups (migration 002), idempotent `init-keywords` |
| 4: speed | `72ebbb0` | Parallel search and fetch, length-batched embeddings (345 s → 77 s, same vectors), per-event concurrency, cached LLM clients with timeouts, retries only for transient errors |
| B1 | `1e87401` | 377 s → 97 s per build, judger scores unchanged |
| 5: job API | `3ce61e2` | `POST /v1/jobs`, `GET /v1/jobs/{id}`, `GET /v1/events` (migration 003); `/v1/events:build` unchanged |
| 6: cost and quality | `24e03df`, `a2306b5`, `9857623` | Judger input fits its context; summary judged once per event; no keyword call without candidates; grouping in batches; new `uncertain_resolution` step (3 → 12 events per run on the sample); B2 |
| Per-event metrics | `e2b90fa` | Latency per event in the harness; eval history in `context.md` |
| 7: containers | `7ea099f`, `6ef5b90` | Multi-stage image (deps at build time, CPU-only torch, non-root, healthcheck); compose with healthchecks, container networking, `admin` service, optional schema-less API user; Airflow secrets moved to `apps/dags/.env`; LF for `.sh`; B3 (concurrency 8 gave nothing, back to 4) |
| 8: UI | `dd6619e`, `1e3ac31` | `GET /v1/events` filters, `GET /v1/events/{id}`, `GET /v1/keywords`; Gradio UI (Build tab, Events tab) in `apps/web/gradio-ui`; UI CI |

## Results on the recorded sample (B0 → B3)

- Latency per build 377 s → 128 s while events per build went 4.3 → 11.7; latency per event 120 s → 11 s.
- Judger scores flat or better (resolution 0.922 → 0.974); 1 attempt per agent call; no failed runs.

## Hard constraints

All kept: no UUIDs to LLMs (guard test); no prompt file edited (hash manifest; new step uses new `v1.0.0` files); judgers queued after the response; `/v1/events:build` request and response unchanged; settings from `apps/back/.env` with per-step fallbacks.

## To deploy or merge

- `uv run migrate` on the real database for migrations 001–003 (already applied to the local `tellme_db`).
- `docker compose build` before running the API container.
- Copy `apps/dags/.env` into the main checkout before starting Airflow there; rotate the Airflow secrets that are in git history.
- `main` gained 3 commits since the branch point (`7cce0a2`, `ba2831e`, `ab17f06`); `ab17f06` adds a `.gitattributes` rule and this branch adds `.gitattributes` too, so expect a small conflict there.
- The owner's `.env` still sets retries 10 / 30 and judger temperature 1.0 (code defaults 3 / 3 and 0).
