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

    def submit(self, request: EventRequest, user_id: Optional[UUID] = None) -> tuple[dict, bool]:
        """Store a queued job, or return the active job for the same request (whoever submitted it). Returns
        (job, created). `user_id` is audit only: it records who submitted a new job and grants nothing."""
        digest = request_hash(request)
        for _ in range(3):  # the active job may finish between the insert and the select
            with self.db.connection() as conn:
                cursor = conn.cursor(row_factory=dict_row)
                cursor.execute("""
                    INSERT INTO build_jobs (status, request, request_hash, user_id) VALUES ('queued', %s, %s, %s)
                    ON CONFLICT (request_hash) WHERE status IN ('queued', 'running') DO NOTHING
                    RETURNING *""", (Jsonb(request.model_dump(mode="json")), digest, user_id))
                row = cursor.fetchone()
                if row:
                    return row, True
                cursor.execute("SELECT * FROM build_jobs WHERE request_hash = %s AND status IN ('queued', 'running')",
                               (digest,))
                row = cursor.fetchone()
                if row:
                    return row, False
        raise RuntimeError("Could not submit the job; try again.")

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

    def submit(self, request: EventRequest, user_id: Optional[UUID] = None) -> tuple[dict, bool]:
        job, created = self.store.submit(request, user_id)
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
            return
        try:
            self.store.succeed(job_id, build_event_response(result.events).model_dump(mode="json"),
                               result.failed_events)
        except Exception as e:
            self.logger.exception(f"Job {job_id}: the result could not be stored.")
            self._fail(job_id, f"the result could not be stored: {type(e).__name__}: {e}")
            return
        for task in judger_tasks.tasks:  # after the job is succeeded: never on the result's path
            self.judgers.submit(task.func, *task.args, **task.kwargs)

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
