"""Daily digest: ask the TellMe API to run one build per user over that user's own interests, then wait while it
emails each user their new events. The API does the work (`POST /v1/digests:run`); this DAG only starts and
polls it. Needs TELLME_DIGEST_TOKEN (the API's DIGEST_SERVICE_TOKEN)."""

import json
import logging
import os
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pendulum
from airflow import DAG
from airflow.exceptions import AirflowException
from airflow.providers.standard.operators.python import PythonOperator

DIGEST_URL = os.getenv("TELLME_DIGEST_URL", "http://host.docker.internal:8000/v1/digests")
POLL_SECONDS = 30
# Builds run one at a time, one per user (users with the same topics share one): allow for several.
MAX_WAIT_SECONDS = int(os.getenv("TELLME_DIGEST_MAX_WAIT_SECONDS", "10800"))


def _call(method: str, url: str) -> dict:
    token = os.getenv("TELLME_DIGEST_TOKEN", "").strip()
    if not token:
        raise AirflowException("TELLME_DIGEST_TOKEN is not set (the API's DIGEST_SERVICE_TOKEN).")
    request = Request(url, method=method, data=b"" if method == "POST" else None,
                      headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=60) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise AirflowException(f"Digest API returned HTTP {exc.code}: {body[:1000]}") from exc
    except URLError as exc:
        raise AirflowException(f"Could not reach the digest API: {exc.reason}") from exc


def start_digest() -> str:
    run = _call("POST", f"{DIGEST_URL}:run")
    logging.info("Digest run %s: %s, %s users to build", run["digest_id"], run["status"], run.get("users_count"))
    return run["digest_id"]


def wait_for_digest(ti) -> dict:
    digest_id = ti.xcom_pull(task_ids="start_digest")
    deadline = time.monotonic() + MAX_WAIT_SECONDS
    while True:
        run = _call("GET", f"{DIGEST_URL}/{digest_id}")
        if run["status"] != "running":
            break
        if time.monotonic() > deadline:
            raise AirflowException(f"Digest run {digest_id} still running after {MAX_WAIT_SECONDS} s.")
        time.sleep(POLL_SECONDS)
    logging.info("Digest run %s: build %s, delivery %s, %s emails sent, %s failed", digest_id, run["build_status"],
                 run["delivery_status"], run["emails_sent"], run["emails_failed"])
    if run["status"] == "failed":
        raise AirflowException(f"Digest run {digest_id} failed: {run.get('error') or run.get('delivery_error')}")
    return {k: run[k] for k in ("build_status", "delivery_status", "emails_sent", "emails_failed")}


with DAG(
    dag_id="daily_digest",
    description="One build per user over their own interests, then each user's email digest.",
    schedule="0 7 * * *",  # an hour after build_events_daily
    start_date=pendulum.datetime(2026, 12, 12, tz="Asia/Kuala_Lumpur"),
    catchup=False,
    tags=["tellme", "digest"],
) as dag:
    start = PythonOperator(task_id="start_digest", python_callable=start_digest)
    wait = PythonOperator(task_id="wait_for_digest", python_callable=wait_for_digest,
                          execution_timeout=pendulum.duration(seconds=MAX_WAIT_SECONDS + 600))
    start >> wait
