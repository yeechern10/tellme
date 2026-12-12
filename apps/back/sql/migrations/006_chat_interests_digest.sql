-- Chat agent, learned interests, Today page and daily digest
-- (see `.agent/plans/2026-12-12-chat-interests-digest-design.md`).

-- Optional email for the daily digest; unique case-insensitively when set.
ALTER TABLE users ADD COLUMN IF NOT EXISTS email TEXT;
CREATE UNIQUE INDEX IF NOT EXISTS uq_users_email_lower ON users (lower(email)) WHERE email IS NOT NULL;
-- Set when the user finishes the sign-up interest step.
ALTER TABLE users ADD COLUMN IF NOT EXISTS onboarded_at TIMESTAMPTZ;

-- Learned interests. `score` is the value as of `updated_at`; it halves every INTEREST_HALF_LIFE_DAYS.
-- topic_key: keyword id (text), ISO location code, or company id (text).
CREATE TABLE IF NOT EXISTS user_topic_interest (
    user_id     UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    topic_type  TEXT NOT NULL CHECK (topic_type IN ('keyword', 'location', 'company')),
    topic_key   TEXT NOT NULL,
    score       REAL NOT NULL,
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (user_id, topic_type, topic_key)
);

-- Chat
CREATE TABLE IF NOT EXISTS chat_conversations (
    id          UUID PRIMARY KEY DEFAULT uuidv7(),
    user_id     UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    title       TEXT NOT NULL DEFAULT '',
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_chat_conversations_user ON chat_conversations (user_id, updated_at DESC);

-- Messages are stored as the LLM saw them: refs only, never database ids.
CREATE TABLE IF NOT EXISTS chat_messages (
    id               UUID PRIMARY KEY DEFAULT uuidv7(),
    conversation_id  UUID NOT NULL REFERENCES chat_conversations(id) ON DELETE CASCADE,
    role             TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'tool')),
    content          TEXT NOT NULL DEFAULT '',
    tool_calls       JSONB,
    tool_call_id     TEXT,
    job_id           UUID,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp()
);
CREATE INDEX IF NOT EXISTS idx_chat_messages_conversation ON chat_messages (conversation_id, created_at);

-- Per-conversation refs (E_n events, A_n articles, J_n jobs) for the ids the LLM must not see.
CREATE TABLE IF NOT EXISTS chat_refs (
    conversation_id  UUID NOT NULL REFERENCES chat_conversations(id) ON DELETE CASCADE,
    ref              TEXT NOT NULL,
    kind             TEXT NOT NULL CHECK (kind IN ('event', 'article', 'job')),
    target_id        UUID NOT NULL,
    PRIMARY KEY (conversation_id, ref),
    UNIQUE (conversation_id, kind, target_id)
);

-- Where a job came from, and for chat builds the conversation to answer in.
ALTER TABLE build_jobs ADD COLUMN IF NOT EXISTS source TEXT NOT NULL DEFAULT 'api';
ALTER TABLE build_jobs ADD COLUMN IF NOT EXISTS conversation_id UUID
    REFERENCES chat_conversations(id) ON DELETE SET NULL;
CREATE INDEX IF NOT EXISTS idx_build_jobs_user_source ON build_jobs (user_id, source, created_at);

-- Daily digest: one shared build, then email delivery. Build and delivery outcomes are kept apart.
CREATE TABLE IF NOT EXISTS digest_runs (
    id               UUID PRIMARY KEY DEFAULT uuidv7(),
    job_id           UUID REFERENCES build_jobs(id) ON DELETE SET NULL,
    queries          JSONB NOT NULL DEFAULT '[]',
    build_status     TEXT NOT NULL DEFAULT 'running'
                     CHECK (build_status IN ('running', 'succeeded', 'failed', 'skipped')),
    delivery_status  TEXT NOT NULL DEFAULT 'pending'
                     CHECK (delivery_status IN ('pending', 'running', 'succeeded', 'partial', 'failed', 'skipped')),
    error            TEXT,
    delivery_error   TEXT,
    users_count      INTEGER NOT NULL DEFAULT 0,
    emails_sent      INTEGER NOT NULL DEFAULT 0,
    emails_failed    INTEGER NOT NULL DEFAULT 0,
    started_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at      TIMESTAMPTZ
);
-- At most one digest run whose build or delivery is still in progress.
CREATE UNIQUE INDEX IF NOT EXISTS uq_digest_runs_active ON digest_runs ((true))
    WHERE build_status = 'running' OR delivery_status IN ('pending', 'running');

-- One row per user, event and channel: a claim before sending, then 'sent'. An expired claim may be retried.
CREATE TABLE IF NOT EXISTS event_deliveries (
    user_id        UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    event_id       UUID NOT NULL REFERENCES events(id) ON DELETE CASCADE,
    channel        TEXT NOT NULL CHECK (channel IN ('email')),
    status         TEXT NOT NULL CHECK (status IN ('claimed', 'sent')),
    digest_run_id  UUID REFERENCES digest_runs(id) ON DELETE SET NULL,
    claimed_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    sent_at        TIMESTAMPTZ,
    PRIMARY KEY (user_id, event_id, channel)
);
