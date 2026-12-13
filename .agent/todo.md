# To do

Open work that is not planned yet. When an item becomes a plan, save the plan under `.agent/plans/` and link it here; when it is done, remove it (the decision goes in `decisions.md`).

## Embedding model memory release strategy

- **Why:** the API loads `BAAI/bge-m3` once in the FastAPI lifespan (`app/main.py`, `app.state.embedding_model`) and keeps it in memory for the life of the process, CPU only. On the dev machine that was enough, together with the rest of the stack, for the OS to run critically low on memory (2026-12-12: Claude Code stopped the idle API and the UI to free memory).
- **What uses it:** article and event embeddings in a build (`app/llm/embedding.py`), similar-article and keyword matching, chat tools (`search_events`, `search_articles`), interest resolution from chat, filters and imports (`resolve_keyword`). Between builds it serves only short query texts.
- **Options to weigh:**
  - Lazy load on first use and unload after an idle period (e.g. no embed call for N minutes), behind the existing lock; the cost is a reload (several seconds) on the next build or chat turn.
  - Move embedding out of the API process: a separate embedding service (e.g. bge-m3 served by Ollama or Hugging Face TEI) called over HTTP, so the API stays small and the model's memory is managed in one place. Vectors must stay identical (or the stored ones re-embedded); check with a min-cosine comparison as in Phase 4.
  - Lower the footprint without changing vectors much: fp16 / quantized weights, fewer torch threads, freeing tokenizer caches after a build. Any change to the vectors needs its own eval (similar-article matching, keyword candidates).
- **Done when:** idle API memory is measured before and after, the chosen option is recorded in `decisions.md`, and build latency / judger scores are compared on the baseline sample if vectors can change.

## Send only unlinked articles to the grouping agent

- **Why:** `group` (`app/core/pipeline.py`) passes every article the search returned (`state.to_process_ids`) to `group_articles_by_event`, including articles already linked to an event. Their groups are filtered out only afterwards (`not state.articles[i].event_ids`), so the LLM reads them for nothing. With per-user digest builds, users with overlapping topics find mostly known articles, and a build whose results are all linked still makes a grouping call whose answer is thrown away.
- **Change:** build the grouping input from articles with no `event_ids` (and not discarded); skip the call when none remain. Linked articles keep returning their events through `existing_event_ids`, so the response is unchanged.
- **Check:** grouping loses the linked articles as context; resolution still sees their events through the similar-article lookup. Compare grouping tokens, event counts and judger scores on the baseline sample (B4), plus a test that an all-linked build makes no grouping call.

## Stop re-reviewing articles that stay uncertain

- **Why:** an article neither grouping nor the uncertain step (`resolve_uncertain`) could place is stored as neither linked nor discarded, so every later search that finds it sends it through grouping and the uncertain review (up to 4,000 characters of text) again.
- **Change:** store the uncertain outcome on the article (e.g. `uncertain_reviews` count and `last_reviewed_at`, a migration) and leave it out of grouping and review after N reviews or for some days; let a new similar article or a manual reset bring it back.
- **Check:** uncertain-step tokens and calls per build fall on repeated builds; events per run on the baseline sample stay within noise.
