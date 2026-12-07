import json
import logging
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pendulum
from airflow import DAG
from airflow.exceptions import AirflowException
from airflow.providers.standard.operators.python import PythonOperator


EVENTS_BUILD_URL = os.getenv(
    "TELLME_EVENTS_BUILD_URL",
    "http://host.docker.internal:8000/v1/events:build",
)
REQUEST_BODY = {
    "query_list": ["petaling jaya malaysia", "nvidia", "artificial intelligence"],
    "time_range": "pd",
    "language": "en",
}


def trigger_events_build() -> None:
    request = Request(
        EVENTS_BUILD_URL,
        data=json.dumps(REQUEST_BODY).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urlopen(request, timeout=900) as response:
            logging.info("Events build API returned HTTP %s", response.status)
    except HTTPError as exc:
        response_body = exc.read().decode("utf-8", errors="replace")
        raise AirflowException(
            f"Events build API returned HTTP {exc.code}: {response_body[:1000]}"
        ) from exc
    except URLError as exc:
        raise AirflowException(f"Could not reach events build API: {exc.reason}") from exc


with DAG(
    dag_id="build_events_daily",
    description="Build events daily from the configured search queries.",
    schedule="0 6 * * *",
    start_date=pendulum.datetime(2026, 12, 7, tz="Asia/Kuala_Lumpur"),
    catchup=False,
    tags=["tellme", "events"],
) as dag:
    PythonOperator(
        task_id="post_events_build_request",
        python_callable=trigger_events_build,
    )
