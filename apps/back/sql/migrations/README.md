# Migrations

`../init.sql` is the frozen base schema. The Postgres container runs it on first start.

Every schema change after that is a new file here named `NNN_short_description.sql` (for example `001_fix_keyword_path_cascade.sql`). `uv run migrate` applies the pending files in name order, each in its own transaction, and records them in `schema_migrations`.

- Never edit a migration that has been applied anywhere. Add a new one.
- Run `uv run migrate --status` to see what is applied and what is pending.
- The test suite builds a database from `init.sql` plus every migration (`tests/db/test_migrations.py`).
