"""The daily digest: one build per user over that user's own topics, then that user's email.

1. `start_digest` makes each user's query list from their own topics: follows first (weight 1.0), then their
   top learned topics (0.7 * score / their highest), at most `DIGEST_MAX_QUERIES`. Each user with topics gets a
   `digest_run_users` row and a job (`source='digest'`); users with identical queries share one job (the job
   API deduplicates by request). Jobs run one at a time (`JOB_WORKERS`), so each build sees the events earlier
   builds stored and links to them instead of repeating them. At most one run is active; asking again returns it.
2. When a job ends, `digest_job_followup` records the outcome on every user row it built (matched by job id)
   and, after a success, emails those users. When no user of the run is building or waiting any more, the run
   is finished: build succeeded / partial / failed, delivery from the users' sends.
3. Delivery to one user: Today's events from the last 24 hours not yet sent (or claimed within the lease) are
   claimed, sent outside any transaction, then marked sent; a failed send releases its claims. A crash between
   sending and marking can resend once the claim expires (at-least-once); a recorded send is never repeated.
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
RUNS, RUN_USERS = TABLE_NAMES["digest_runs"], TABLE_NAMES["digest_run_users"]
RUN_COLUMNS = ("id, build_status, delivery_status, error, delivery_error, users_count, emails_sent, emails_failed, "
               "started_at, finished_at")
ACTIVE_RUN = (f"SELECT {RUN_COLUMNS} FROM {RUNS} "
              "WHERE build_status = 'running' OR delivery_status IN ('pending', 'running')")
INTERRUPTED = "interrupted: the API stopped before the digest finished"


def _query_text(cursor, topic_type: str, key: str, label: str) -> str:
    if topic_type == "location" and "-" in key:
        cursor.execute(f"""SELECT p.name FROM {TABLE_NAMES['locations']} AS l
                           JOIN {TABLE_NAMES['locations']} AS p ON p.code = l.parent_code WHERE l.code = %s""", (key,))
        row = cursor.fetchone()
        return f"{label}, {row['name']}" if row else label
    return label


def user_digest_queries(cursor: psycopg.Cursor, settings: Settings, user_id: UUID) -> list[str]:
    """One user's search queries: follows first, then learned topics by weight; deduplicated, capped."""
    weights = user_topic_weights(cursor, user_id, settings.INTEREST_HALF_LIFE_DAYS,
                                 settings.DIGEST_LEARNED_TOPICS_PER_USER)
    queries, seen = [], set()
    for w in sorted(weights, key=lambda w: (w["how"] != "pinned", -w["weight"], w["label"].lower())):
        if len(queries) >= settings.DIGEST_MAX_QUERIES:
            break
        text = _query_text(cursor, w["topic_type"], w["topic_key"], w["label"])
        if text.lower() not in seen:
            seen.add(text.lower())
            queries.append(text)
    return queries


def run_status(run: dict) -> str:
    """One word for pollers: running until every build and delivery is done; failed if any part failed."""
    if run["build_status"] == "running" or run["delivery_status"] in ("pending", "running"):
        return "running"
    parts = (run["build_status"], run["delivery_status"])
    return "failed" if "failed" in parts or "partial" in parts else "succeeded"


def get_run(db, run_id: UUID) -> Optional[dict]:
    """The run with its per-user builds (`builds`: user_id, job_id, queries, statuses, error)."""
    with db.connection() as conn:
        cursor = conn.cursor(row_factory=dict_row)
        run = cursor.execute(f"SELECT {RUN_COLUMNS} FROM {RUNS} WHERE id = %s", (run_id,)).fetchone()
        if run:
            run["builds"] = cursor.execute(
                f"""SELECT user_id, job_id, queries, build_status, delivery_status, error, finished_at
                    FROM {RUN_USERS} WHERE run_id = %s ORDER BY user_id""", (run_id,)).fetchall()
        return run


def start_digest(db, jobs, settings: Settings) -> dict:
    """Start a digest run (one build per user with topics), or return the active one."""
    with db.connection() as conn:
        cursor = conn.cursor(row_factory=dict_row)
        active = cursor.execute(ACTIVE_RUN).fetchone()
        if active:
            return get_run(db, active["id"])
        users = cursor.execute(f"SELECT id FROM {TABLE_NAMES['users']} ORDER BY id").fetchall()
        plans = [(u["id"], q) for u in users if (q := user_digest_queries(cursor, settings, u["id"]))]
        try:
            with conn.transaction():
                cursor.execute(f"""INSERT INTO {RUNS} (build_status, delivery_status, users_count, finished_at)
                                   VALUES (%s, %s, %s, %s) RETURNING id""",
                               ("running", "running", len(plans), None) if plans
                               else ("skipped", "skipped", 0, datetime.now(UTC)))
                run_id = cursor.fetchone()["id"]
                for user_id, queries in plans:
                    cursor.execute(f"INSERT INTO {RUN_USERS} (run_id, user_id, queries) VALUES (%s, %s, %s)",
                                   (run_id, user_id, Jsonb(queries)))
        except psycopg.errors.UniqueViolation:  # started by a concurrent call: return that one
            return get_run(db, cursor.execute(ACTIVE_RUN).fetchone()["id"])

    for user_id, queries in plans:
        def attach(job: dict, user_id=user_id) -> None:  # before the job can run, so its follow-up finds the row
            with db.connection() as conn:
                conn.execute(f"UPDATE {RUN_USERS} SET job_id = %s WHERE run_id = %s AND user_id = %s",
                             (job["id"], run_id, user_id))
        try:
            request = EventRequest(query_list=queries, time_range="pd", language=settings.DIGEST_LANGUAGE)
            job, created = jobs.submit(request, user_id, source="digest", on_stored=attach)
            if not created:  # the same request is already queued or running (e.g. another user's): share it
                attach(job)
        except Exception as e:
            _record_build(db, run_id, user_id, "failed", f"could not submit the build: {type(e).__name__}: {e}")
    if plans:
        _finish_run_if_done(db, run_id)  # every submit may have failed
    return get_run(db, run_id)


def _record_build(db, run_id: UUID, user_id: UUID, status: str, error: Optional[str] = None) -> None:
    failed = status == "failed"
    with db.connection() as conn:
        conn.execute(f"""UPDATE {RUN_USERS}
                         SET build_status = %s, error = %s,
                             delivery_status = CASE WHEN %s THEN 'skipped' ELSE delivery_status END,
                             finished_at = CASE WHEN %s THEN now() ELSE finished_at END
                         WHERE run_id = %s AND user_id = %s""", (status, error, failed, failed, run_id, user_id))


def _record_delivery(db, run_id: UUID, user_id: UUID, status: str) -> None:
    with db.connection() as conn:
        conn.execute(f"UPDATE {RUN_USERS} SET delivery_status = %s, finished_at = now() "
                     "WHERE run_id = %s AND user_id = %s", (status, run_id, user_id))


def _finish_run_if_done(db, run_id: UUID) -> None:
    """Once no user of the run is building or waiting for delivery, write the run's totals and statuses."""
    with db.connection() as conn:
        cursor = conn.cursor(row_factory=dict_row)
        run = cursor.execute(f"SELECT build_status FROM {RUNS} WHERE id = %s FOR UPDATE", (run_id,)).fetchone()
        if run is None or run["build_status"] != "running":
            return
        rows = cursor.execute(f"SELECT build_status, delivery_status FROM {RUN_USERS} WHERE run_id = %s",
                              (run_id,)).fetchall()
        if any(r["build_status"] == "running" or r["delivery_status"] == "pending" for r in rows):
            return
        built = [r for r in rows if r["build_status"] == "succeeded"]
        build = "succeeded" if len(built) == len(rows) else ("partial" if built else "failed")
        sent = sum(r["delivery_status"] == "sent" for r in rows)
        failed = sum(r["delivery_status"] == "failed" for r in rows)
        if not built:
            delivery, error = "skipped", None
        elif any(r["delivery_status"] == "skipped" for r in built):
            delivery, error = "skipped", "SMTP not configured"
        else:
            delivery = "succeeded" if not failed else ("partial" if sent else "failed")
            error = f"{failed} users failed" if failed else None
        cursor.execute(f"""UPDATE {RUNS} SET build_status = %s, delivery_status = %s, delivery_error = %s,
                                  emails_sent = %s, emails_failed = %s, finished_at = now() WHERE id = %s""",
                       (build, delivery, error, sent, failed, run_id))


def deliver_to_user(db, settings: Settings, run_id: Optional[UUID], user: dict, mailer: Mailer,
                    logger: Logger) -> str:
    """Email one user their unsent Today events: 'sent', 'nothing' (no new event) or 'failed'."""
    table = TABLE_NAMES["event_deliveries"]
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
            return "nothing"
    except Exception:
        logger.exception(f"Digest: could not prepare user {user['id']}.")
        return "failed"
    ids = [event.id for event, _, _ in items]
    try:
        subject, text, html_body = render_digest(user, items)
        mailer.send(user["email"], subject, text, html_body)
    except Exception:
        logger.exception(f"Digest: sending to user {user['id']} failed; releasing its claims.")
        with db.connection() as conn:
            conn.execute(f"DELETE FROM {table} WHERE user_id = %s AND channel = 'email' AND status = 'claimed' "
                         "AND event_id = ANY(%s)", (user["id"], ids))
        return "failed"
    with db.connection() as conn:
        conn.execute(f"UPDATE {table} SET status = 'sent', sent_at = now() WHERE user_id = %s AND channel = "
                     "'email' AND event_id = ANY(%s)", (user["id"], ids))
    return "sent"


def deliver_digest(db, settings: Settings, run_id: Optional[UUID], mailer: Optional[Mailer], logger: Logger,
                   user_ids: Optional[list[UUID]] = None) -> dict:
    """Deliver to every user with an email (or only `user_ids`); returns {users, emails, failed}."""
    counts = {"users": 0, "emails": 0, "failed": 0}
    with db.connection() as conn:
        users = conn.cursor(row_factory=dict_row).execute(
            f"""SELECT id, username, email FROM {TABLE_NAMES['users']}
                WHERE email IS NOT NULL AND (%(ids)s::uuid[] IS NULL OR id = ANY(%(ids)s::uuid[])) ORDER BY id""",
            {"ids": user_ids}).fetchall()
    counts["users"] = len(users)
    if mailer is None:
        return counts
    for user in users:
        outcome = deliver_to_user(db, settings, run_id, user, mailer, logger)
        counts["emails"] += outcome == "sent"
        counts["failed"] += outcome == "failed"
    return counts


def recover_digest_runs(db) -> int:
    """At startup: close runs a previous process left active (its jobs were just marked failed, and a delivery
    in progress died with it; its claims expire and are retried by the next run). Returns how many runs."""
    with db.connection() as conn:
        conn.execute(f"""UPDATE {RUN_USERS}
                         SET delivery_status = CASE WHEN build_status = 'running' THEN 'skipped' ELSE 'failed' END,
                             build_status = CASE WHEN build_status = 'running' THEN 'failed' ELSE build_status END,
                             error = COALESCE(error, %(why)s), finished_at = now()
                         WHERE build_status = 'running' OR delivery_status = 'pending'""", {"why": INTERRUPTED})
        cursor = conn.execute(f"""
            UPDATE {RUNS}
            SET delivery_status = CASE WHEN build_status = 'running' THEN 'skipped' ELSE 'failed' END,
                build_status = CASE WHEN build_status = 'running' THEN 'failed' ELSE build_status END,
                error = CASE WHEN build_status = 'running' THEN %(why)s ELSE error END,
                delivery_error = CASE WHEN build_status = 'running' THEN delivery_error ELSE %(why)s END,
                finished_at = now()
            WHERE build_status = 'running' OR delivery_status IN ('pending', 'running')""", {"why": INTERRUPTED})
        return cursor.rowcount


def digest_job_followup(db, settings: Settings, mailer_factory: Callable[[], Optional[Mailer]],
                        logger: Logger) -> Callable[[dict], None]:
    """An on_finished callback: record a build's outcome for every digest user it built, email those users
    after a success, then finish their runs if nothing else is pending."""
    def followup(job: dict) -> None:
        # Matched by job id, not source: a user's digest request can dedupe onto a job someone else submitted.
        with db.connection() as conn:
            rows = conn.cursor(row_factory=dict_row).execute(
                f"""SELECT r.run_id, r.user_id, u.id, u.username, u.email
                    FROM {RUN_USERS} AS r JOIN {TABLE_NAMES['users']} AS u ON u.id = r.user_id
                    WHERE r.job_id = %s AND r.build_status = 'running'""", (job["id"],)).fetchall()
        if not rows:
            return
        mailer = mailer_factory() if job["status"] == "succeeded" else None
        if job["status"] == "succeeded" and mailer is None:
            logger.warning("Digest: SMTP_HOST or SMTP_FROM is not set; no emails sent.")
        for row in rows:
            run_id, user_id = row["run_id"], row["user_id"]
            try:
                if job["status"] != "succeeded":
                    _record_build(db, run_id, user_id, "failed", job.get("error") or "the build failed")
                    continue
                _record_build(db, run_id, user_id, "succeeded")
                if mailer is None:
                    outcome = "skipped"
                elif not row["email"]:
                    outcome = "no_email"
                else:
                    outcome = deliver_to_user(db, settings, run_id, row, mailer, logger)
                _record_delivery(db, run_id, user_id, outcome)
            except Exception:  # keep the row terminal so the run can finish
                logger.exception(f"Digest: delivery to user {user_id} failed.")
                _record_delivery(db, run_id, user_id, "failed")
        for run_id in {row["run_id"] for row in rows}:
            _finish_run_if_done(db, run_id)
    return followup
