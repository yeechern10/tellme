"""Pure formatting from API JSON to what the components show. No Gradio, no HTTP, so it is easy to test."""

import re
from datetime import datetime
from typing import Optional

EVENT_COLUMNS = ["Last published (UTC)", "Importance", "Title", "Articles", "Keywords"]
FEED_COLUMNS = EVENT_COLUMNS + ["Matched by"]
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


def country_choices(nodes: list[dict]) -> list[tuple[str, str]]:
    """Countries only, by name, for a profile's country; first entry clears it."""
    countries = sorted((n for n in nodes if n["kind"] == "country"), key=lambda n: n["name"])
    return [("Not set", "")] + [(f"{n['name']} ({n['code']})", n["code"]) for n in countries]


def follow_location_choices(nodes: list[dict]) -> list[tuple[str, str]]:
    """Every country and subdivision (subdivisions indented), without counts, to follow."""
    return [((" " if n["kind"] == "subdivision" else "") + f"{n['name']} ({n['code']})", n["code"]) for n in nodes]


def follow_keyword_choices(nodes: list[dict]) -> list[tuple[str, str]]:
    """The keyword tree, indented, without counts, to follow."""
    return [("\u2003" * (n["depth"] - 1) + n["label"], n["source_id"]) for n in nodes]


def matched_by_text(matched_by: list[dict]) -> str:
    return ", ".join(f"{m['type']}: {m['label']}" for m in matched_by)


def feed_rows(events: list[dict]) -> list[list]:
    return [row + [matched_by_text(event.get("matched_by", []))]
            for row, event in zip(event_rows(events), events, strict=True)]


def subscription_choices(subs: dict) -> dict[str, list[tuple[str, str]]]:
    """What can be unfollowed: keywords by source_id, locations by code, companies by id."""
    return {
        "keywords": [(" › ".join(k["path"]), k["source_id"]) for k in subs["keywords"]],
        "locations": [(f"{loc['name']} ({loc['code']})", loc["code"]) for loc in subs["locations"]],
        "companies": [(c["name"], c["id"]) for c in subs["companies"]],
    }


def subscriptions_markdown(subs: dict) -> str:
    choices = subscription_choices(subs)
    if not any(choices.values()):
        return "You follow nothing yet. Follow keywords, places or companies below; your feed shows matching events."
    lines = []
    for title, key in (("Keywords", "keywords"), ("Locations", "locations"), ("Companies", "companies")):
        shown = ", ".join(label for label, _ in choices[key]) or "none"
        lines.append(f"**{title}:** {shown}")
    return "\n\n".join(lines)


def account_markdown(user: dict) -> str:
    details = " · ".join(x for x in (user.get("country_code"), user.get("user_language")) if x)
    return f"Logged in as **{user['username']}**" + (f" ({details})" if details else "")


TODAY_COLUMNS = ["Title", "Last published (UTC)", "Importance", "Rank", "Why"]
IMPORT_STATUS = (("added", "Added"), ("already", "Already followed"), ("not_matched", "Not matched"))


def needs_onboarding(user: dict) -> bool:
    return not user.get("onboarded_at")


def today_rows(events: list[dict]) -> list[list]:
    rows = []
    for event in events:
        importance = event.get("importance_score")
        why = ", ".join(f"{m['label']} ({m['how']})" for m in event.get("matched_by", []))
        rows.append([event["title"], _date(event["published_at_range"][1], zone=False),
                     f"{importance:.2f}" if importance is not None else "", f"{event['rank']:.2f}", why])
    return rows


def import_report_markdown(items: list[dict]) -> str:
    if not items:
        return "The block had no companies, locations or topics."
    lines = []
    for status, title in IMPORT_STATUS:
        shown = [f"{i['text']} ({i['type']})" for i in items if i["status"] == status]
        if shown:
            lines.append(f"**{title} {len(shown)}:** " + ", ".join(shown))
    return "\n\n".join(lines)


def learned_choices(interests: dict) -> list[tuple[str, str]]:
    """What can be forgotten, as `type/key` values."""
    return [(f"{i['label']} ({i['type']})", f"{i['type']}/{i['key']}") for i in interests["learned"]]


def interests_markdown(interests: dict) -> str:
    learned = interests["learned"]
    shown = (", ".join(f"{i['label']} ({i['score']:.1f})" for i in learned) if learned
             else "nothing learned yet: the Events tab, opened events and chat teach it, silently")
    return (f"### Followed\n\n{subscriptions_markdown(interests['pinned'])}\n\n"
            f"### Learned from what you read and ask\n\n{shown}")


CITED_COLUMNS = ["Cited event", "Date"]
_EVENT_REF = re.compile(r"\bE_\d+\b")


def _day(event: dict) -> str:
    when = event.get("end") or event.get("start")
    return when[:10] if when else ""


def link_refs(text: str, cited_events: list[dict]) -> str:
    """Replace each known `E_n` with the event's title in bold and its date; unknown refs stay as they are."""
    known = {e["ref"]: e for e in cited_events}

    def show(match: re.Match) -> str:
        event = known.get(match.group(0))
        if not event:
            return match.group(0)
        day = _day(event)
        return f"**{event['title']}**" + (f" ({day})" if day else "")

    return _EVENT_REF.sub(show, text)


def chat_history(messages: list[dict], cited_events: list[dict]) -> list[dict]:
    """Chatbot messages: the user's and the assistant's only, with event refs shown as titles."""
    return [{"role": m["role"], "content": link_refs(m["content"], cited_events) if m["role"] == "assistant"
             else m["content"]} for m in messages if m["role"] in ("user", "assistant")]


def cited_rows(cited_events: list[dict]) -> list[list]:
    return [[e["title"], _day(e)] for e in cited_events]


def conversation_choices(conversations: list[dict]) -> list[tuple[str, str]]:
    return [(c["title"] or "New conversation", c["id"]) for c in conversations]
