-- Locations (ISO 3166-1 countries, ISO 3166-2 subdivisions) and companies tagged on events, and user
-- subscriptions to them. `uv run init-locations` fills `locations`; companies are created as events and
-- subscriptions name them.

CREATE TABLE IF NOT EXISTS locations (
    code              TEXT PRIMARY KEY,               -- 'US', 'US-CA'
    name              TEXT NOT NULL,
    kind              TEXT NOT NULL CHECK (kind IN ('country', 'subdivision')),
    country_code      TEXT NOT NULL,                  -- the country itself for a country
    parent_code       TEXT REFERENCES locations(code),  -- the country for a subdivision; NULL for a country
    subdivision_type  TEXT,
    CHECK ((kind = 'country') = (parent_code IS NULL))
);
CREATE INDEX IF NOT EXISTS idx_locations_country_code ON locations (country_code);

CREATE TABLE IF NOT EXISTS companies (
    id                  UUID PRIMARY KEY DEFAULT uuidv7(),
    name                TEXT NOT NULL,
    normalized_name     TEXT NOT NULL UNIQUE,
    aliases             TEXT[] NOT NULL DEFAULT '{}',
    normalized_aliases  TEXT[] NOT NULL DEFAULT '{}',
    ticker              TEXT,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_updated        TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_companies_normalized_aliases ON companies USING GIN (normalized_aliases);

CREATE TABLE IF NOT EXISTS event_locations (
    event_id       UUID NOT NULL REFERENCES events(id) ON DELETE CASCADE,
    location_code  TEXT NOT NULL REFERENCES locations(code),
    PRIMARY KEY (event_id, location_code)
);
CREATE INDEX IF NOT EXISTS idx_event_locations_location ON event_locations (location_code);

CREATE TABLE IF NOT EXISTS event_companies (
    event_id    UUID NOT NULL REFERENCES events(id) ON DELETE CASCADE,
    company_id  UUID NOT NULL REFERENCES companies(id) ON DELETE CASCADE,
    PRIMARY KEY (event_id, company_id)
);
CREATE INDEX IF NOT EXISTS idx_event_companies_company ON event_companies (company_id);

CREATE TABLE IF NOT EXISTS user_locations (
    user_id        UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    location_code  TEXT NOT NULL REFERENCES locations(code),
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (user_id, location_code)
);

CREATE TABLE IF NOT EXISTS user_companies (
    user_id     UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    company_id  UUID NOT NULL REFERENCES companies(id) ON DELETE CASCADE,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (user_id, company_id)
);
CREATE INDEX IF NOT EXISTS idx_user_companies_company ON user_companies (company_id);
