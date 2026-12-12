"""Build jobs: POST /v1/jobs starts a build in the background, GET /v1/jobs/{id} reads its state.

Rules (decision log, Phase 5):
- A job is stored in `build_jobs` before it runs, so its state survives a dropped connection or a restart.
- Submitting a request identical to a queued or running job returns that job instead of starting a paid build.
- Jobs run one at a time (`JOB_WORKERS`) on their own thread pool; `/v1/events:build` is not affected.
- A job is `succeeded` only once its result is stored. If storing the result fails, the job is `failed`.
- Judgers are queued only after the job is `succeeded`, on a separate executor; a job never waits for them.
- On startup, jobs left `queued` or `running` by a previous process are marked `failed` (not re-run: a re-run
  costs money and finds different news); finished jobs older than `JOB_RETENTION_DAYS` are deleted.
"""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from logging import Logger
from typing import Callable, Optional
from uuid import UUID

from fastapi import BackgroundTasks
from langfuse import observe
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from ..db.connect_db import Database
from ..schemas import EventRequest, build_event_response
from .pipeline import BuildResult

RESTART_ERROR = "interrupted: the API stopped before the job finished; submit it again"

BuildFn = Callable[[EventRequest, BackgroundTasks], BuildResult]


def request_hash(request: EventRequest) -> str:
    return hashlib.sha256(json.dumps(request.model_dump(mode="json"), sort_keys=True).encode()).hexdigest()


class JobStore:
    def __init__(self, db: Database):
        self.db = db

    def submit(self, request: EventRequest, user_id: Optional[UUID] = None, source: str = "api",
               conversation_id: Optional[UUID] = None) -> tuple[dict, bool]:
        """Store a queued job, or return the active job for the same request (whoever submitted it). Returns
        (job, created). `user_id` is audit only: it records who submitted a new job and grants nothing.
        `source` (api, subscriptions, chat, digest) and `conversation_id` (chat builds) are stored on new jobs."""
        digest = request_hash(request)
        for _ in range(3):  # the active job may finish between the insert and the select
            with self.db.connection() as conn:
                cursor = conn.cursor(row_factory=dict_row)
                cursor.execute("""
                    INSERT INTO build_jobs (status, request, request_hash, user_id, source, conversation_id)
                    VALUES ('queued', %s, %s, %s, %s, %s)
                    ON CONFLICT (request_hash) WHERE status IN ('queued', 'running') DO NOTHING
                    RETURNING *""", (Jsonb(request.model_dump(mode="json")), digest, user_id, source,
                                     conversation_id))
                row = cursor.fetchone()
                if row:
                    return row, True
                cursor.execute("SELECT * FROM build_jobs WHERE request_hash = %s AND status IN ('queued', 'running')",
                               (digest,))
                row = cursor.fetchone()
                if row:
                    return row, False
        raise RuntimeError("Could not submit the job; try again.")

    def count_recent(self, user_id: UUID, source: str, hours: int) -> int:
        """Jobs of `source` the user submitted in the last `hours` (any status)."""
        with self.db.connection() as conn:
            return conn.execute("""SELECT count(*) FROM build_jobs WHERE user_id = %s AND source = %s
                                   AND created_at > now() - make_interval(hours => %s)""",
                                (user_id, source, hours)).fetchone()[0]

    def get(self, job_id: UUID) -> Optional[dict]:
        with self.db.connection() as conn:
            return conn.cursor(row_factory=dict_row).execute(
                "SELECT * FROM build_jobs WHERE id = %s", (job_id,)).fetchone()

    def start(self, job_id: UUID) -> bool:
        with self.db.connection() as conn:
            return conn.execute("""UPDATE build_jobs SET status = 'running', started_at = now()
                                   WHERE id = %s AND status = 'queued' RETURNING id""", (job_id,)).fetchone() is not None

    def succeed(self, job_id: UUID, result: dict, failed_events: list[dict]) -> None:
        with self.db.connection() as conn:
            conn.execute("""UPDATE build_jobs SET status = 'succeeded', result = %s, failed_events = %s,
                            finished_at = now() WHERE id = %s""", (Jsonb(result), Jsonb(failed_events), job_id))

    def fail(self, job_id: UUID, error: str) -> None:
        with self.db.connection() as conn:
            conn.execute("""UPDATE build_jobs SET status = 'failed', error = %s, finished_at = now()
                            WHERE id = %s""", (error, job_id))

    def recover(self) -> int:
        """Mark jobs a previous process left queued or running as failed. Call before accepting jobs."""
        with self.db.connection() as conn:
            return conn.execute("""UPDATE build_jobs SET status = 'failed', error = %s, finished_at = now()
                                   WHERE status IN ('queued', 'running')""", (RESTART_ERROR,)).rowcount

    def cleanup(self, retention_days: int) -> int:
        with self.db.connection() as conn:
            return conn.execute("DELETE FROM build_jobs WHERE finished_at < now() - make_interval(days => %s)",
                                (retention_days,)).rowcount


class JobRunner:
    def __init__(self, store: JobStore, build: BuildFn, logger: Logger, workers: int = 1):
        self.store = store
        self.build = build
        self.logger = logger
        self.jobs = ThreadPoolExecutor(max_workers=max(1, workers), thread_name_prefix="job")
        self.judgers = ThreadPoolExecutor(max_workers=1, thread_name_prefix="job-judger")
        # follow-up work after a job finishes (chat replies, digest delivery); blocking calls belong here
        self.followups = ThreadPoolExecutor(max_workers=2, thread_name_prefix="job-followup")
        self.on_finished: list[Callable[[dict], None]] = []  # called with the job row once it is terminal

    def submit(self, request: EventRequest, user_id: Optional[UUID] = None, source: str = "api",
               conversation_id: Optional[UUID] = None,
               on_stored: Optional[Callable[[dict], None]] = None) -> tuple[dict, bool]:
        """Store and schedule a job. `on_stored` runs with a new job before it is scheduled, so whatever it
        records is in place before the job can finish."""
        job, created = self.store.submit(request, user_id, source=source, conversation_id=conversation_id)
        if created and on_stored:
            on_stored(job)
        if created:
            self.jobs.submit(self.run, job["id"], request)
        return job, created

    def run(self, job_id: UUID, request: EventRequest) -> None:
        if not self.store.start(job_id):
            return
        judger_tasks = BackgroundTasks()
        try:
            result = self._traced_build(job_id, request, judger_tasks)
        except Exception as e:
            self.logger.exception(f"Job {job_id} failed.")
            self._fail(job_id, f"{type(e).__name__}: {e}")
            self._finished(job_id)
            return
        try:
            self.store.succeed(job_id, build_event_response(result.events).model_dump(mode="json"),
                               result.failed_events)
        except Exception as e:
            self.logger.exception(f"Job {job_id}: the result could not be stored.")
            self._fail(job_id, f"the result could not be stored: {type(e).__name__}: {e}")
            self._finished(job_id)
            return
        for task in judger_tasks.tasks:  # after the job is succeeded: never on the result's path
            self.judgers.submit(task.func, *task.args, **task.kwargs)
        self._finished(job_id)

    def count_recent(self, user_id: UUID, source: str, hours: int) -> int:
        return self.store.count_recent(user_id, source, hours)

    def _finished(self, job_id: UUID) -> None:
        """Hand the terminal job to each on_finished callback on the follow-up executor; a callback's failure is
        logged and never changes the job."""
        if not self.on_finished:
            return
        try:
            job = self.store.get(job_id)
        except Exception:
            self.logger.exception(f"Job {job_id}: could not load it for its follow-ups.")
            return
        for callback in self.on_finished:
            self.followups.submit(self._safe, callback, job)

    def _safe(self, callback: Callable[[dict], None], job: dict) -> None:
        try:
            callback(job)
        except Exception:
            self.logger.exception(f"Job {job['id']}: a follow-up failed.")

    @observe(name="build_events_job")
    def _traced_build(self, job_id: UUID, request: EventRequest, judger_tasks: BackgroundTasks) -> BuildResult:
        self.logger.info(f"Job {job_id} started.")
        return self.build(request, judger_tasks)

    def _fail(self, job_id: UUID, error: str) -> None:
        try:
            self.store.fail(job_id, error)
        except Exception:  # left `running`; the next startup marks it failed
            self.logger.exception(f"Job {job_id}: could not record the failure.")

    def shutdown(self) -> None:
        """Stop without waiting: queued jobs stay `queued` and running ones `running` until the next startup
        marks them failed."""
        self.jobs.shutdown(wait=False, cancel_futures=True)
        self.judgers.shutdown(wait=False, cancel_futures=True)
        self.followups.shutdown(wait=False, cancel_futures=True)
