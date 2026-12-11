-- Build jobs for the job API (POST /v1/jobs, GET /v1/jobs/{id}). Results survive a restart.
CREATE TABLE IF NOT EXISTS build_jobs (
    id              UUID PRIMARY KEY DEFAULT uuidv7(),
    status          TEXT NOT NULL CHECK (status IN ('queued', 'running', 'succeeded', 'failed')),
    request         JSONB NOT NULL,
    request_hash    TEXT NOT NULL,
    result          JSONB,          -- EventResponse, set when succeeded
    failed_events   JSONB,          -- events left out of the result: [{"title", "error"}]
    error           TEXT,           -- why the job failed
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    started_at      TIMESTAMPTZ,
    finished_at     TIMESTAMPTZ
);

-- At most one active job per request: a duplicate submit returns the active job.
CREATE UNIQUE INDEX IF NOT EXISTS uq_build_jobs_active_request
    ON build_jobs (request_hash) WHERE status IN ('queued', 'running');
CREATE INDEX IF NOT EXISTS idx_build_jobs_finished_at ON build_jobs (finished_at);
