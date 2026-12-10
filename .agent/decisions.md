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
