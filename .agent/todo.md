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
