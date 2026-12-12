"""Pure formatting from API JSON to what the components show. No Gradio, no HTTP, so it is easy to test."""

from datetime import datetime
from typing import Optional

EVENT_COLUMNS = ["Last published (UTC)", "Importance", "Title", "Articles", "Keywords"]
TIME_RANGES = [("Past day", "pd"), ("Past week", "pw"), ("Past month", "pm"), ("Past year", "py")]
FINISHED = ("succeeded", "failed")


def _date(value: Optional[str], zone: bool = True) -> str:
    if not value:
        return ""
    shown = datetime.fromisoformat(value.replace("Z", "+00:00")).strftime("%Y-%m-%d %H:%M")
    return f"{shown} UTC" if zone else shown


def keyword_choices(nodes: list[dict]) -> list[tuple[str, str]]:
    """Dropdown entries (label, source_id) in tree order, indented by depth, with event counts."""
    choices = [("All keywords", "")]
    for node in nodes:
        indent = "\u2003" * (node["depth"] - 1)
        choices.append((f"{indent}{node['label']} ({node['event_count']})", node["source_id"]))
    return choices


def location_choices(nodes: list[dict]) -> list[tuple[str, str]]:
    """Dropdown entries (label, code): each country, then its subdivisions indented, with event counts."""
    choices = [("All locations", "")]
    for node in nodes:
        indent = " " if node["kind"] == "subdivision" else ""
        choices.append((f"{indent}{node['name']} ({node['event_count']})", node["code"]))
    return choices


def company_choices(nodes: list[dict]) -> list[tuple[str, str]]:
    """Dropdown entries (label, name) in the API's order (most events first), with event counts."""
    return [("All companies", "")] + [(f"{n['name']} ({n['event_count']})", n["name"]) for n in nodes]


def date_bound(day: Optional[str], end_of_day: bool) -> Optional[str]:
    """A picked date (YYYY-MM-DD, or a datetime string) as an inclusive UTC bound for the API."""
    if not day:
        return None
    day = str(day).strip()[:10]
    datetime.strptime(day, "%Y-%m-%d")  # raises ValueError on a bad date
    return f"{day}T23:59:59Z" if end_of_day else f"{day}T00:00:00Z"


def event_rows(events: list[dict]) -> list[list]:
    rows = []
    for event in events:
        keywords = ", ".join(k["label"] for k in event["keywords"][:3])
        if len(event["keywords"]) > 3:
            keywords += f" +{len(event['keywords']) - 3}"
        rows.append([_date(event["published_at_range"][1], zone=False), round(event["importance_score"], 2), event["title"],
                     len(event["articles"]), keywords])
    return rows


def event_markdown(event: dict) -> str:
    start, end = event["published_at_range"]
    lines = [f"## {event['title']}", "",
             f"**Importance** {event['importance_score']:.2f} · **Published** "
             + (_date(start) if start == end else f"{_date(start)} – {_date(end)}"), "",
             event["summary"], ""]
    if event.get("locations"):
        lines += ["**Locations** " + ", ".join(f"{loc['name']} ({loc['code']})" for loc in event["locations"]), ""]
    if event.get("companies"):
        lines += ["**Companies** " + ", ".join(c["name"] for c in event["companies"]), ""]
    if event["keywords"]:
        lines += ["### Keywords", ""] + [f"- {' › '.join(k['path'])}" for k in event["keywords"]] + [""]
    lines += [f"### Articles ({len(event['articles'])})", ""]
    for article in event["articles"]:
        meta = " · ".join(x for x in (article.get("source"), _date(article.get("published_at"))) if x)
        title = article["title"].replace("[", "\\[").replace("]", "\\]")
        lines.append(f"- [{title}]({article['link']})" + (f" — {meta}" if meta else ""))
    return "\n".join(lines)


def parse_queries(text: str) -> list[str]:
    """One query per line; blank lines and duplicates dropped, order kept."""
    seen: dict[str, None] = {}
    for line in text.splitlines():
        if line.strip():
            seen.setdefault(line.strip(), None)
    return list(seen)


def job_markdown(job: dict) -> str:
    lines = [f"**Job** `{job['job_id']}` · **Status** {job['status']}"]
    times = [(label, job.get(key)) for label, key in
             (("submitted", "created_at"), ("started", "started_at"), ("finished", "finished_at"))]
    lines.append("\n" + " · ".join(f"{label} {_date(value)}" for label, value in times if value))
    if job.get("error"):
        lines.append(f"\n**Error:** {job['error']}")
    if job.get("failed_events"):
        lines.append(f"\n{len(job['failed_events'])} event(s) left out because a step failed.")
    if job["status"] == "succeeded" and job.get("result") is not None:
        lines.append(f"\n{len(job['result']['events'])} event(s) built.")
    return "\n".join(lines)


def job_results_markdown(job: dict) -> str:
    if job["status"] != "succeeded" or not job.get("result"):
        return ""
    events = sorted(job["result"]["events"], key=lambda e: e["importance_score"], reverse=True)
    return "\n\n---\n\n".join(event_markdown(e) for e in events) or "No events found."
