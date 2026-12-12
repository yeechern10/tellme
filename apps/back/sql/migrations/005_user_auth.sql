-- Password login and session tokens for users; who submitted a build job.
-- Existing users keep password_hash NULL: they cannot log in until an operator sets credentials
-- (see `.agent/decisions.md`, "User accounts").

ALTER TABLE users ADD COLUMN IF NOT EXISTS password_hash TEXT;

-- Usernames are compared case-insensitively, so 'Ana' and 'ana' cannot both exist.
CREATE UNIQUE INDEX IF NOT EXISTS uq_users_username_lower ON users (lower(username));

-- init.sql declares this table, but databases built before it was added lack it.
CREATE TABLE IF NOT EXISTS sessions (
    id          UUID PRIMARY KEY DEFAULT uuidv7(),
    user_id     UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    token_hash  BYTEA NOT NULL UNIQUE
                CHECK (octet_length(token_hash) = 32),
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    expires_at  TIMESTAMPTZ NOT NULL,
    revoked_at  TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS idx_sessions_user_id ON sessions (user_id);
CREATE INDEX IF NOT EXISTS idx_sessions_expires_at ON sessions (expires_at);

-- Diagnostic only: never extends expires_at.
ALTER TABLE sessions ADD COLUMN IF NOT EXISTS last_used_at TIMESTAMPTZ;

-- Audit: who submitted the job. Deleting the user keeps the job and clears this.
ALTER TABLE build_jobs ADD COLUMN IF NOT EXISTS user_id UUID REFERENCES users(id) ON DELETE SET NULL;
