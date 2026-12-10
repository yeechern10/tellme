import json
import html
import logging
import os
import smtplib
import ssl
from email.message import EmailMessage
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


def trigger_events_build() -> dict:
    request = Request(
        EVENTS_BUILD_URL,
        data=json.dumps(REQUEST_BODY).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urlopen(request, timeout=900) as response:
            response_body = response.read().decode("utf-8", errors="replace")
            logging.info("Events build API returned HTTP %s", response.status)
            try:
                response_body = json.dumps(
                    json.loads(response_body), ensure_ascii=False, indent=2
                )
            except json.JSONDecodeError:
                pass
            return {"status_code": response.status, "body": response_body}
    except HTTPError as exc:
        response_body = exc.read().decode("utf-8", errors="replace")
        raise AirflowException(
            f"Events build API returned HTTP {exc.code}: {response_body[:1000]}"
        ) from exc
    except URLError as exc:
        raise AirflowException(f"Could not reach events build API: {exc.reason}") from exc


def email_events_build_result(ti) -> None:
    smtp_host = os.getenv("TELLME_EMAIL_SMTP_HOST", "").strip()
    from_address = os.getenv("TELLME_EMAIL_FROM", "").strip()
    recipients = [
        address.strip()
        for address in os.getenv("TELLME_EMAIL_TO", "").split(",")
        if address.strip()
    ]
    missing = [
        name
        for name, value in (
            ("TELLME_EMAIL_SMTP_HOST", smtp_host),
            ("TELLME_EMAIL_FROM", from_address),
            ("TELLME_EMAIL_TO", recipients),
        )
        if not value
    ]
    if missing:
        raise AirflowException(
            "Email is not configured. Set: " + ", ".join(missing)
        )

    smtp_port = int(os.getenv("TELLME_EMAIL_SMTP_PORT", "587"))
    username = os.getenv("TELLME_EMAIL_SMTP_USERNAME", "").strip()
    password = os.getenv("TELLME_EMAIL_SMTP_PASSWORD", "")
    if bool(username) != bool(password):
        raise AirflowException(
            "Set both TELLME_EMAIL_SMTP_USERNAME and "
            "TELLME_EMAIL_SMTP_PASSWORD, or leave both empty."
        )

    result = ti.xcom_pull(task_ids="post_events_build_request")
    if not result:
        raise AirflowException("The events build task returned no response to email.")

    try:
        payload = json.loads(result["body"])
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        raise AirflowException("The events build API response is not valid JSON.") from exc

    # The endpoint normally returns a list. Accept common wrapper keys as well,
    # in case the response envelope is introduced later.
    if isinstance(payload, dict):
        payload = payload.get("events", payload.get("results", payload.get("data")))
    if not isinstance(payload, list):
        raise AirflowException("The events build API response does not contain an event list.")

    def importance(event: dict) -> float:
        try:
            return float(event.get("importance_score") or 0)
        except (AttributeError, TypeError, ValueError):
            return 0.0

    def plain_text(value) -> str:
        return str(value if value is not None else "—").replace("\r\n", "\n")

    def html_text(value) -> str:
        return html.escape(plain_text(value)).replace("\n", "<br>\n")

    sorted_events = sorted(
        (event for event in payload if isinstance(event, dict)),
        key=importance,
        reverse=True,
    )
    event_sections = []
    html_event_sections = []
    for event in sorted_events:
        date_range = event.get("published_at_range")
        if isinstance(date_range, (list, tuple)) and len(date_range) >= 2:
            published_range = f"{date_range[0]} — {date_range[1]}"
        elif isinstance(date_range, (list, tuple)) and date_range:
            published_range = str(date_range[0])
        else:
            published_range = "—"

        score = event.get("importance_score")
        try:
            score_display = f"{float(score):g}" if score is not None else "—"
        except (TypeError, ValueError):
            score_display = str(score)

        event_sections.append(
            f"{plain_text(event.get('title'))}\n"
            f"{plain_text(event.get('summary'))}\n"
            f"Importance: {score_display}\n"
            f"Published: {plain_text(published_range)}"
        )
        html_event_sections.append(
            '<section style="margin:16px 0;padding:16px;border:1px solid #d9e2f0;'
            'border-radius:8px;background:#ffffff">'
            f"<h2 style=\"margin:0 0 10px;color:#17365d;font-size:18px\">{html_text(event.get('title'))}</h2>"
            f"<p style=\"margin:0 0 12px;line-height:1.5;color:#333\">{html_text(event.get('summary'))}</p>"
            '<table role="presentation" style="font-size:13px;color:#555">'
            f"<tr><td style=\"padding:3px 12px 3px 0\"><strong>Importance</strong></td><td>{html.escape(score_display)}</td></tr>"
            f"<tr><td style=\"padding:3px 12px 3px 0\"><strong>Published</strong></td><td>{html_text(published_range)}</td></tr>"
            "</table></section>"
        )

    events_plain_text = "\n\n------------------------------\n\n".join(event_sections) or "No events were returned."
    events_html = "\n".join(html_event_sections) or '<p style="color:#666">No events were returned.</p>'
    report_date = pendulum.now('Asia/Kuala_Lumpur').to_date_string()

    message = EmailMessage()
    message["Subject"] = (
        "TellMe daily event build - "
        f"{pendulum.now('Asia/Kuala_Lumpur').to_date_string()}"
    )
    message["From"] = from_address
    message["To"] = ", ".join(recipients)
    message.set_content(
        f"Daily event build\n"
        f"Date: {report_date}\n"
        f"HTTP status: {result['status_code']}\n"
        f"Events: {len(sorted_events)}\n\n"
        f"{events_plain_text}\n"
    )
    message.add_alternative(
        '<!doctype html><html><body style="margin:0;padding:24px;background:#f3f6fa;'
        'font-family:Arial,Helvetica,sans-serif;color:#222">'
        '<main style="max-width:760px;margin:0 auto">'
        '<h1 style="margin:0 0 8px;color:#17365d;font-size:24px">Daily event build</h1>'
        '<p style="margin:0 0 18px;color:#666;font-size:13px">'
        f"{html.escape(report_date)} &nbsp;|&nbsp; HTTP {html.escape(str(result['status_code']))}"
        f" &nbsp;|&nbsp; {len(sorted_events)} events</p>"
        f"{events_html}</main></body></html>",
        subtype="html",
    )

    use_ssl = os.getenv("TELLME_EMAIL_SMTP_SSL", "").lower()
    if use_ssl:
        use_ssl = use_ssl in {"1", "true", "yes"}
    else:
        use_ssl = smtp_port == 465

    try:
        if use_ssl:
            with smtplib.SMTP_SSL(
                smtp_host, smtp_port, timeout=30, context=ssl.create_default_context()
            ) as server:
                if username:
                    server.login(username, password)
                server.send_message(message)
        else:
            with smtplib.SMTP(smtp_host, smtp_port, timeout=30) as server:
                server.ehlo()
                server.starttls(context=ssl.create_default_context())
                server.ehlo()
                if username:
                    server.login(username, password)
                server.send_message(message)
    except (OSError, smtplib.SMTPException) as exc:
        raise AirflowException(f"Could not send the events result email: {exc}") from exc

    logging.info("Sent events build result email to %s recipient(s)", len(recipients))


with DAG(
    dag_id="build_events_daily",
    description="Build events daily from the configured search queries.",
    schedule="0 6 * * *",
    start_date=pendulum.datetime(2026, 12, 7, tz="Asia/Kuala_Lumpur"),
    catchup=False,
    tags=["tellme", "events"],
) as dag:
    post_events_build_request = PythonOperator(
        task_id="post_events_build_request",
        python_callable=trigger_events_build,
        show_return_value_in_logs=False,
    )
    send_events_build_email = PythonOperator(
        task_id="email_events_build_result",
        python_callable=email_events_build_result,
        retries=2,
    )

    post_events_build_request >> send_events_build_email
