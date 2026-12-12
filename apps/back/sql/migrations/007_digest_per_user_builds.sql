-- The daily digest builds per user (supersedes the shared build of 006): one digest run, one row per user with
-- that user's queries, the job that builds them (users with identical queries share a job) and their outcome.
CREATE TABLE IF NOT EXISTS digest_run_users (
    run_id           UUID NOT NULL REFERENCES digest_runs(id) ON DELETE CASCADE,
    user_id          UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    job_id           UUID REFERENCES build_jobs(id) ON DELETE SET NULL,
    queries          JSONB NOT NULL DEFAULT '[]',
    build_status     TEXT NOT NULL DEFAULT 'running'
                     CHECK (build_status IN ('running', 'succeeded', 'failed')),
    delivery_status  TEXT NOT NULL DEFAULT 'pending'
                     CHECK (delivery_status IN ('pending', 'sent', 'nothing', 'no_email', 'failed', 'skipped')),
    error            TEXT,
    finished_at      TIMESTAMPTZ,
    PRIMARY KEY (run_id, user_id)
);
CREATE INDEX IF NOT EXISTS idx_digest_run_users_job ON digest_run_users (job_id);

-- A run's job and queries now live per user; a run's build can partly fail.
ALTER TABLE digest_runs DROP COLUMN IF EXISTS job_id, DROP COLUMN IF EXISTS queries;
ALTER TABLE digest_runs DROP CONSTRAINT IF EXISTS digest_runs_build_status_check;
ALTER TABLE digest_runs ADD CONSTRAINT digest_runs_build_status_check
    CHECK (build_status IN ('running', 'succeeded', 'partial', 'failed', 'skipped'));
