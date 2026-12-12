#!/bin/sh
# Runs once, when the Postgres volume is first initialized (after 01-init.sql).
set -e
if [ -z "$APP_DB_USER" ] || [ -z "$APP_DB_PASSWORD" ]; then
    echo "APP_DB_USER / APP_DB_PASSWORD not set: no separate API database user; the API uses the .env user."
    exit 0
fi
psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" \
    -v app_user="$APP_DB_USER" -v app_password="$APP_DB_PASSWORD" \
    -f /docker-entrypoint-initdb.d/app_user.sql.in
