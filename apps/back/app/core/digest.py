"""The daily digest: one shared build over every user's top topics, then one email per user.

1. `start_digest` ranks topics across users (each user's follows weigh 1.0, their top learned topics
   0.7 * score / their highest), turns the best `DIGEST_MAX_QUERIES` into search queries and submits one job
   (`source='digest'`). At most one digest run is active at a time; asking again returns it.
2. When the job ends, `digest_job_followup` records the build outcome; after a success it delivers.
3. `deliver_digest`: for each user with an email, Today's events from the last 24 hours not yet sent (or claimed
   within the lease) are claimed, sent outside any transaction, then marked sent; a failed send releases its
   claims. A crash between sending and marking can resend once the claim expires (at-least-once); a recorded
   send is never repeated.
"""

from datetime import UTC, datetime, timedelta
from logging import Logger
from typing import Callable, Optional
from uuid import UUID

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from ..db.schema import TABLE_NAMES
from ..db.today import DELIVERY_CLAIM_LEASE_MINUTES, list_today_events, user_topic_weights
from ..schemas import EventRequest
from .config import Settings
from .mailer import Mailer, render_digest

WINDOW = timedelta(hours=24)


def _query_text(cursor, topic_type: str, key: str, label: str) -> str:
    if topic_type == "location" and "-" in key:
        cursor.execute(f"""SELECT p.name FROM {TABLE_NAMES['locations']} AS l
                           JOIN {TABLE_NAMES['locations']} AS p ON p.code = l.parent_code WHERE l.code = %s""", (key,))
        row = cursor.fetchone()
        return f"{label}, {row['name']}" if row else label
    return label


def digest_queries(cursor: psycopg.Cursor, settings: Settings) -> list[str]:
    """Search queries for the shared build: topics by summed weight across users, then by label."""
    cursor.execute(f"SELECT id FROM {TABLE_NAMES['users']} ORDER BY id")
    totals: dict[tuple[str, str], list] = {}
    for row in cursor.fetchall():
        for w in user_topic_weights(cursor, row["id"], settings.INTEREST_HALF_LIFE_DAYS,
                                    settings.DIGEST_LEARNED_TOPICS_PER_USER):
            entry = totals.setdefault((w["topic_type"], w["topic_key"]), [0.0, w["label"]])
            entry[0] += w["weight"]
    queries, seen = [], set()
    for (topic_type, key), (_total, label) in sorted(totals.items(), key=lambda kv: (-kv[1][0], kv[1][1].lower())):
        text = _query_text(cursor, topic_type, key, label)
        if text.lower() not in seen:
            seen.add(text.lower())
            queries.append(text)
        if len(queries) >= settings.DIGEST_MAX_QUERIES:
            break
    return queries


RUN_COLUMNS = ("id, job_id, queries, build_status, delivery_status, error, delivery_error, users_count, emails_sent, "
               "emails_failed, started_at, finished_at")


def run_status(run: dict) -> str:
    """One word for pollers: running until both build and delivery are done; failed if either failed."""
    if run["build_status"] == "running" or run["delivery_status"] in ("pending", "running"):
        return "running"
    return "failed" if "failed" in (run["build_status"], run["delivery_status"]) else "succeeded"


def get_run(db, run_id: UUID) -> Optional[dict]:
    with db.connection() as conn:
        return conn.cursor(row_factory=dict_row).execute(
            f"SELECT {RUN_COLUMNS} FROM {TABLE_NAMES['digest_runs']} WHERE id = %s", (run_id,)).fetchone()


def start_digest(db, jobs, settings: Settings) -> dict:
    """Start a digest run, or return the active one. An empty query list finishes at once (nothing to build)."""
    active_sql = f"""SELECT {RUN_COLUMNS} FROM {TABLE_NAMES['digest_runs']}
                     WHERE build_status = 'running' OR delivery_status IN ('pending', 'running')"""
    with db.connection() as conn:
        cursor = conn.cursor(row_factory=dict_row)
        active = cursor.execute(active_sql).fetchone()
        if active:
            return active
        queries = digest_queries(cursor, settings)
        try:
            with conn.transaction():
                cursor.execute(f"""INSERT INTO {TABLE_NAMES['digest_runs']} (queries, build_status, delivery_status,
                                                                         finished_at)
                                   VALUES (%s, %s, %s, %s) RETURNING {RUN_COLUMNS}""",
                               (Jsonb(queries), "running" if queries else "skipped",
                                "pending" if queries else "skipped", None if queries else datetime.now(UTC)))
                run = cursor.fetchone()
        except psycopg.errors.UniqueViolation:  # started by a concurrent call: return that one
            return cursor.execute(active_sql).fetchone()
    if not queries:
        return run

    def attach(job: dict) -> None:  # before the job can run, so its follow-up finds this run
        with db.connection() as conn:
            conn.execute(f"UPDATE {TABLE_NAMES['digest_runs']} SET job_id = %s WHERE id = %s", (job["id"], run["id"]))

    try:
        request = EventRequest(query_list=queries, time_range="pd", language=settings.DIGEST_LANGUAGE)
        job, created = jobs.submit(request, None, source="digest", on_stored=attach)
        if not created:
            attach(job)  # the same request is already running: deliver when it ends
    except Exception as e:
        _finish_build(db, run["id"], "failed", f"could not submit the build: {type(e).__name__}: {e}")
    return get_run(db, run["id"])


def _finish_build(db, run_id: UUID, status: str, error: Optional[str] = None) -> None:
    failed = status == "failed"
    with db.connection() as conn:
        conn.execute(f"""UPDATE {TABLE_NAMES['digest_runs']}
                         SET build_status = %s, error = %s,
                             delivery_status = CASE WHEN %s THEN 'skipped' ELSE 'running' END,
                             finished_at = CASE WHEN %s THEN now() ELSE finished_at END
                         WHERE id = %s""", (status, error, failed, failed, run_id))


def deliver_digest(db, settings: Settings, run_id: UUID, mailer: Optional[Mailer], logger: Logger) -> dict:
    """Email each user with an address their unsent Today events; record the outcome on the run."""
    counts = {"users": 0, "emails": 0, "failed": 0}
    table = TABLE_NAMES["event_deliveries"]
    if mailer is None:
        logger.warning("Digest: SMTP_HOST or SMTP_FROM is not set; no emails sent.")
        _finish_delivery(db, run_id, "skipped", counts, "SMTP not configured")
        return counts
    with db.connection() as conn:
        users = conn.cursor(row_factory=dict_row).execute(
            f"SELECT id, username, email FROM {TABLE_NAMES['users']} WHERE email IS NOT NULL ORDER BY id").fetchall()
    counts["users"] = len(users)
    for user in users:
        try:
            with db.connection() as conn:  # claim, then commit before sending
                cursor = conn.cursor(row_factory=dict_row)
                items = list_today_events(cursor, user["id"], datetime.now(UTC) - WINDOW, settings.TODAY_MAX_EVENTS,
                                          settings.INTEREST_HALF_LIFE_DAYS, settings.DIGEST_LEARNED_TOPICS_PER_USER,
                                          exclude_delivered_channel="email")
                claimed = set()
                for event, _rank, _matched in items:
                    cursor.execute(f"""
                        INSERT INTO {table} (user_id, event_id, channel, status, digest_run_id)
                        VALUES (%(u)s, %(e)s, 'email', 'claimed', %(r)s)
                        ON CONFLICT (user_id, event_id, channel) DO UPDATE
                            SET status = 'claimed', claimed_at = now(), digest_run_id = EXCLUDED.digest_run_id
                            WHERE {table}.status = 'claimed'
                              AND {table}.claimed_at <= now() - make_interval(mins => {DELIVERY_CLAIM_LEASE_MINUTES})
                        RETURNING event_id""", {"u": user["id"], "e": event.id, "r": run_id})
                    if cursor.fetchone():
                        claimed.add(event.id)
            items = [item for item in items if item[0].id in claimed]
            if not items:
                continue
        except Exception:
            logger.exception(f"Digest: could not prepare user {user['id']}.")
            counts["failed"] += 1
            continue
        ids = [event.id for event, _, _ in items]
        try:
            subject, text, html_body = render_digest(user, items)
            mailer.send(user["email"], subject, text, html_body)
        except Exception:
            logger.exception(f"Digest: sending to user {user['id']} failed; releasing its claims.")
            counts["failed"] += 1
            with db.connection() as conn:
                conn.execute(f"DELETE FROM {table} WHERE user_id = %s AND channel = 'email' AND status = 'claimed' "
                             "AND event_id = ANY(%s)", (user["id"], ids))
            continue
        counts["emails"] += 1
        with db.connection() as conn:
            conn.execute(f"UPDATE {table} SET status = 'sent', sent_at = now() WHERE user_id = %s AND channel = "
                         "'email' AND event_id = ANY(%s)", (user["id"], ids))
    status = "succeeded" if not counts["failed"] else ("partial" if counts["emails"] else "failed")
    _finish_delivery(db, run_id, status, counts, None if status == "succeeded" else f"{counts['failed']} users failed")
    return counts


def _finish_delivery(db, run_id: UUID, status: str, counts: dict, error: Optional[str]) -> None:
    with db.connection() as conn:
        conn.execute(f"""UPDATE {TABLE_NAMES['digest_runs']}
                         SET delivery_status = %s, delivery_error = %s, users_count = %s, emails_sent = %s,
                             emails_failed = %s, finished_at = now() WHERE id = %s""",
                     (status, error, counts["users"], counts["emails"], counts["failed"], run_id))


def recover_digest_runs(db) -> int:
    """At startup: close runs a previous process left active (its jobs were just marked failed, and a delivery
    in progress died with it; its claims expire and are retried by the next run). Returns how many."""
    with db.connection() as conn:
        cursor = conn.execute(f"""
            UPDATE {TABLE_NAMES['digest_runs']}
            SET delivery_status = CASE WHEN build_status = 'running' THEN 'skipped' ELSE 'failed' END,
                build_status = CASE WHEN build_status = 'running' THEN 'failed' ELSE build_status END,
                error = CASE WHEN build_status = 'running' THEN %(why)s ELSE error END,
                delivery_error = CASE WHEN build_status = 'running' THEN delivery_error ELSE %(why)s END,
                finished_at = now()
            WHERE build_status = 'running' OR delivery_status IN ('pending', 'running')""",
                              {"why": "interrupted: the API stopped before the digest finished"})
        return cursor.rowcount


def digest_job_followup(db, settings: Settings, mailer_factory: Callable[[], Optional[Mailer]],
                        logger: Logger) -> Callable[[dict], None]:
    """An on_finished callback: record a digest build's outcome, then deliver after a success."""
    def followup(job: dict) -> None:
        # Matched by job id, not source: a digest request can dedupe onto a job someone else submitted.
        with db.connection() as conn:
            row = conn.execute(f"SELECT id FROM {TABLE_NAMES['digest_runs']} WHERE job_id = %s AND build_status = "
                               "'running'", (job["id"],)).fetchone()
        if row is None:
            return
        run_id = row[0]
        if job["status"] != "succeeded":
            _finish_build(db, run_id, "failed", job.get("error") or "the build failed")
            return
        _finish_build(db, run_id, "succeeded")
        try:
            deliver_digest(db, settings, run_id, mailer_factory(), logger)
        except Exception as e:  # keep the run terminal so pollers stop
            logger.exception("Digest delivery failed.")
            _finish_delivery(db, run_id, "failed", {"users": 0, "emails": 0, "failed": 0}, f"{type(e).__name__}: {e}")
    return followup
