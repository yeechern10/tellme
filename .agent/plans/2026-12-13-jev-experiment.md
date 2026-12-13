# Plan: offline experiment — can a local Jev-style decision model replace the judgers and article grouping?

## Context

The owner wants to try **Jev** (a "decision model": given a state, a question and options, it returns a calibrated
probability per option) as a cheaper replacement for the LLM judgers and some agents. Before replacing anything,
run an experiment: take the current model's answer as `y_true`, Jev's probabilities as `y_prob`, and measure the loss.

Agreed in brainstorming (2026-12-13):

- **Which Jev:** the local open-weights **jev-style** package (`chaoliangUNSW/Jev-Style-0.8B-Decision-v3`; 25,600-token
  input, unlimited options, many questions per state, CPU-capable). Not the hosted TypeSafe Jev, not Ollama (Jev is
  not in the Ollama library; the GGUF builds need llama.cpp + their own scorer). 2B v4 is a fallback backend.
- **Labels come from Langfuse**, not new paid calls: every agent call's input and DeepSeek output, and every gemma
  judger `overall_score`, are already there from past builds and B0–B3 replays. Only Jev (and, for the noise floor,
  local gemma) is run.
- **Judgers (all five):** `y_true` is the **gemma4:e4b** judger (Ollama, temperature 1.0), not DeepSeek.
- **Grouping, option B:** per article a 3-way type (event / non-event / uncertain) + per pair of event articles
  "same specific event?" (yes/no). Groups = connected components of yes-pairs. Avoids the label-switching problem of
  fixed classes 0–8 (DeepSeek's `G_1` ≠ Jev's class 0) and has no cap on groups.
- **Noise floor:** re-judge ~200 exported calls with gemma once more to measure gemma-vs-gemma agreement.
- **Results are agreement, not accuracy:** judger results are agreement with gemma, grouping results agreement with
  DeepSeek. Neither label is ground truth; the report says so in its headings.
- Decision to switch production is **not** part of this plan; the owner decides from the report.

## Approach

A standalone experiment tool beside `tools/baseline.py`: `uv run jev-exp export | run | gemma-rerun | report`.
No change to the pipeline, prompts, API or DAG.

### Data: `export`
- Langfuse SDK (`init_langfuse()` from `app/packages/observability.py`, then `get_client().api`): list scores named
  `overall_score` (optionally `--since`, `--judger`, `--prompt-version`). Each score's `metadata` has `judger_name`,
  `prompt_version`, `judger_prompt_version`, `model_name`; `observation_id` is the step span read in `run_agent`
  (`app/llm/agent_runner.py`, `get_current_observation_id()` after `invoke_with_retries`).
- **Matching a score to its agent call:** use the exact `score_ref` suffix encoded in the deterministic score id
  (`{trace_id}-{judger_name}-{score_ref}.overall_score`, `llm_judger.py`) together with the matching
  `total_attempts` score id (`{trace_id}-{step}_attempts-{score_ref}`, `agent_runner.py`) for that call's attempt
  count. Among the span's child GENERATION observations (LangChain callback), identify the final successful one from
  the attempt evidence and by validating its output against the step's schema; never assume the last child
  generation succeeded. If the API data doesn't establish a unique match and a valid final output, **skip and count**.
- From the matched generation: HumanMessage content = `agent_input`; output re-validated with the step schema and
  dumped with `model_dump_json()` = `agent_output` (what the judger saw).
- Write `apps/back/experiments/jev/datasets/<name>.jsonl`, one row per call:
  `{step, trace_id, observation_id, score_ref, agent_prompt_version, judger_prompt_version, agent_input,
  agent_output, gemma_score}`. Datasets hold article titles/text → **git-ignored** (same rule as `baselines/samples/`).
  Print counts per step and prompt version, and skip counts by reason.

### Jev backend
- `tools/jev_experiment/backend.py`: a small `JevBackend` protocol `decide(state, questions) -> probabilities`;
  `JevStyleBackend` wraps `jev_style.JevStyle.from_pretrained(<repo>, revision pinned)`. `--release 0.8b|2b`.
- `jev-style[torch]` goes in a new **optional dependency group `jev`** in `apps/back/pyproject.toml`
  (`uv sync --group jev`), so the API image (`--no-dev`, default groups) is unchanged. Check it resolves with the
  existing `torch>=2.15` / `transformers>=5.19` pins and the CPU index first; if not, fall back to the repo's
  standalone `jev_style_decision.py` (needs only torch + transformers).

### Task 1 — judgers (`tools/jev_experiment/judger_task.py`)
- **Anchor audit first:** for every included judger and prompt version, record a mapping from each of the six levels
  `0.0, 0.2, 0.4, 0.6, 0.8, 1.0` to that rubric's own anchor text (stored in the experiment config, e.g.
  `tools/jev_experiment/anchors.py`, keyed by judger + version). Confirm the rubric actually defines those levels; if
  not, define and document an explicit mapping or exclude that version. Never apply one rubric's anchors to another.
  (E.g. summary judger v3.1.0 also has an importance-range scale; only its overall-score anchors are used.)
- State: judger rubric text (`get_prompt(judger_name, version=judger_prompt_version)`) + `agent_input` +
  `agent_output`, with the middle of `agent_input` cut by the existing `fit_agent_input`
  (`app/llm/evaluation/llm_judger.py`) at Jev's context (25,600 tokens for 0.8B v3).
- Question: Jev **Score** over the six levels, each option described by its audited anchor text.
- `y_true`: gemma score rounded to the nearest level; raw score kept for MAE.

### Task 2 — grouping (`tools/jev_experiment/grouping_task.py`)
- From each exported grouping call: articles (`article_ref`, `title`, `source_name`, `published_at`) from
  `agent_input`; DeepSeek's labels from `agent_output` (`EventGroupingAgentResult`,
  `app/llm/outputs/article_event_grouping.py`): type per article (event / non_event / uncertain), and same-group
  pairs.
- State: the article list as the agent sees it (refs only, no UUIDs) plus the **exact versioned
  `article_event_grouping_agent` prompt text** for the call's `agent_prompt_version` (read with `get_prompt`, file
  untouched); record that version. If it ever had to be summarised for context limits, record the summarised rules
  and that limitation in the run config and report.
- Questions (asked in v3's many-questions-per-state mode):
  - per article: Choice `event / non_event / uncertain` → type metrics, reported separately;
  - **fixed pair universe:** all unordered pairs among articles **DeepSeek** labelled as event, independent of Jev's
    type predictions (pairs are asked even when Jev typed one article non-event or uncertain): yes/no "do these two
    titles report the same specific event?". (~n²/2; 44 articles ≈ 900 at most — the smoke run checks question count,
    state size and CPU time.)
- Jev groups: connected components of in-universe pairs with p ≥ threshold (default 0.5; `report` sweeps 0.3–0.8).
  Caveat stated in the report: because groups are built over DeepSeek's event articles, ARI measures how Jev groups
  *those* articles; a real replacement would group Jev's own event articles (type and pair errors combined).

### Task 3 — gemma noise floor (`gemma-rerun`)
- Re-run the gemma judger on a fixed random sample (~200, seed recorded, stratified by step) of exported rows using
  the same code path as `score_agent_output` (same prompt version, temperature from `.env`, `fit_agent_input`).
- **Must not post to Langfuse:** score ids are deterministic, so posting would overwrite the original scores. Patch
  `llm_judger.get_client` with a **fail-closed** stub: `create_score` is captured locally and not forwarded; any other
  attribute access raises (no delegation to the real client, unlike `_ScoreCapture` in `tools/baseline.py`).
- Store the second score next to the first in `experiments/jev/results/<dataset>-gemma-rerun.json`.

### Metrics and report (`tools/jev_experiment/metrics.py`, `report`)
Judgers — per judger and prompt version, n, for Jev / constant baseline / gemma-rerun (where applicable), under the
heading "agreement with gemma":
- cross-entropy over the 6 levels; MAE of expected score vs raw gemma score; Spearman; exact-level accuracy;
  calibration (ECE, 6 bins).
- Constant baseline: always predict the dataset's level distribution (CE) / mean score (MAE).

Grouping — under the heading "agreement with DeepSeek":
- type: 3-way cross-entropy, accuracy, confusion matrix, per-class recall (uncertain is the rare class);
- pairs (fixed universe, counts stated): log loss, Brier, AUROC, ECE vs DeepSeek co-membership;
- groups: adjusted Rand index vs DeepSeek groups over DeepSeek's event articles, number of groups vs DeepSeek's,
  per threshold, with the caveat above;
- baselines: "all singleton groups" ARI and "majority type" CE;
- the grouping prompt version used in the state.

Also: Jev wall time per call and per question (CPU), to compare with the B0–B3 judger/grouping latencies.

Results (metrics only, no article text) → `apps/back/experiments/jev/results/<timestamp>-<dataset>.json`, committed;
`report a.json [b.json]` prints the table.

## Steps (in order)

1. `apps/back/pyproject.toml`: dependency group `jev`; script `jev-exp = "tools.jev_experiment.cli:main"`;
   `uv lock`. Verify `uv sync --group jev` on Windows and that the default sync / Docker lock path is unchanged.
2. `apps/back/experiments/jev/.gitignore` (`datasets/`), `results/.gitkeep`.
3. `tools/jev_experiment/metrics.py` + `tests/unit/test_jev_metrics.py` first (TDD): level rounding, CE, MAE,
   Spearman, ECE, ARI, connected components, fixed pair universe and pair labels from an `EventGroupingAgentResult`,
   constant baselines.
4. `tools/jev_experiment/export.py` + `tests/unit/test_jev_export.py` with a fake Langfuse API: score → span →
   generations; exact score-ref matching; **retries** (a failed generation followed by a successful one, and a span
   whose last generation failed); **multi-batch** calls (`B1`, `B2`); unmatched rows skipped and counted; no UUIDs
   other than Langfuse ids in rows.
5. Anchor audit: `tools/jev_experiment/anchors.py` with the per-judger, per-version mapping; a test that every
   included judger/version has six documented levels and that excluded versions are listed.
6. `tools/jev_experiment/backend.py` (+ a `FakeJevBackend` for tests), `judger_task.py`, `grouping_task.py`;
   tests on the fake backend: questions built correctly, pair universe independent of Jev's types, grouping state
   contains the exact prompt text for the row's version, state within the token budget, probabilities parsed,
   **no UUID pattern in any Jev state**.
7. `gemma-rerun` + tests that the fail-closed stub captures `create_score`, raises on any other client use, and that
   no Langfuse write reaches the real client.
8. `cli.py` (`export`, `run --task judgers|grouping --release 0.8b --limit N`, `gemma-rerun --n 200`, `report`).
9. Real run: export → `run --limit 5` smoke on judgers and `--limit 1` on grouping (check question count, state size,
   CPU time) → full run → gemma-rerun → report.
10. Docs: `.agent/context.md` (testing layout: the experiment tool; current baselines: the Jev results table, dated,
    with dataset, models and prompt versions), `.agent/decisions.md` entry (experiment design: Langfuse labels,
    option B grouping with fixed pair universe, Score over audited anchor levels, jev-style 0.8B v3 local),
    `CLAUDE.md` commands line, `.agent/todo.md` follow-up "decide on Jev replacement from results".

## Hard constraints touched

- **No UUIDs to LLMs:** Jev is a new model receiving pipeline data. Inputs are the exported agent inputs/outputs,
  which already contain only `A_n`/`E_n`/`K_n` refs; Langfuse trace/observation ids stay in the dataset row, never in
  the Jev state. A unit test asserts no UUID pattern in any Jev state.
- **Prompt files frozen:** rubrics and the grouping prompt are read, never edited; no new prompt versions.
- **Judgers never block `/v1/events:build`, DAG contract, settings fallbacks:** untouched (offline tool only).

## Risks

- **`y_true` is weak.** gemma at temperature 1.0 is noisy and scores cluster near 0.9; the constant baseline and the
  gemma-rerun floor are there so a low MAE isn't misread. DeepSeek grouping is one sample, not ground truth.
- **Mixed prompt versions** in Langfuse (judgers v1–v3.1, summary agent v1.0/v1.1). Report per prompt version;
  default filter to current versions (grouping judger v3.0.0, summary judger v3.1.0, etc.); the anchor audit decides
  which older versions are usable.
- **Langfuse structure** (span vs generation, retries, multi-batch calls) may not map cleanly; skipped rows are counted
  by reason and reported. Langfuse retention/API rate limits may cap the export.
- **jev-style dependency** may conflict with pinned torch/transformers; fallback to the standalone scorer file.
- **CPU time** for grouping pairs (n² questions on 0.8B). Smoke-test one call; if too slow, cap pairs to those within
  a time window or with embedding similarity above a floor (report the cap and its effect on the pair universe).
- **0.8B v3 is a Jev imitation** (79% agreement with the real Jev on its typed set). A poor result says "this local
  model can't", not "Jev can't"; the backend protocol leaves room to add the hosted Jev later.

## Verification

- `uv run pytest tests/unit` (new tests + existing hard-constraint guards, incl. `test_prompt_versions.py`);
  `uv run ruff check app tests tools`.
- `uv sync` (default groups) still resolves the same lock for the API; spot-check that `jev-style` is absent from
  `uv export --no-dev`.
- Real run: `uv run jev-exp export --since 2026-12-11` → counts and skip reasons per step;
  `uv run jev-exp run --task judgers --limit 5` and `--task grouping --limit 1` → sane probabilities, question counts,
  state sizes and timings; full run; `gemma-rerun --n 200`; `report`.
- Confirm in Langfuse that original `overall_score` values are unchanged after `gemma-rerun`.

## Open

- Pass/fail thresholds for "replace": left to the owner after seeing the report (suggested reading: Jev beats the
  constant baseline clearly and its MAE to gemma is within gemma's own rerun MAE; grouping ARI close to DeepSeek's
  run-to-run ARI, which B3 suggests is itself low).
- Other agents (resolution, uncertain) as Jev Choice tasks: out of scope for this round.
