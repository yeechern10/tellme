"""TellMe UI: browse stored events and start builds through the job API."""

import os

import gradio as gr

from . import views
from .client import ApiError, TellMeClient

POLL_SECONDS = 3
PAGE_SIZE = 25


def build_ui(client: TellMeClient) -> gr.Blocks:
    with gr.Blocks(title="TellMe") as demo:
        gr.Markdown(f"# TellMe\nNews events from the TellMe API at `{client.base_url}`.")

        with gr.Tab("Build"):
            gr.Markdown("Starts a build through `POST /v1/jobs`. **Each build calls paid search and LLM APIs and "
                        "writes to the database**; keep the query list short.")
            queries = gr.Textbox(label="Queries, one per line", lines=4, placeholder="central bank interest rates")
            with gr.Row():
                time_range = gr.Radio(views.TIME_RANGES, value="pd", label="Time range")
                language = gr.Textbox(value="en", label="Language", max_lines=1)
            submit = gr.Button("Start build", variant="primary")
            job_id = gr.State(None)
            job_status = gr.Markdown()
            job_results = gr.Markdown()
            timer = gr.Timer(POLL_SECONDS, active=False)

            def start(text, time_range_value, language_value):
                query_list = views.parse_queries(text)
                if not query_list:
                    return None, "Enter at least one query.", "", gr.Timer(active=False)
                try:
                    created = client.submit_job(query_list, time_range_value, language_value.strip() or "en")
                except ApiError as exc:
                    return None, f"⚠️ {exc}", "", gr.Timer(active=False)
                note = ("" if created["status"] == "queued"
                        else "The same request is already running; following that job.\n\n")
                return created["job_id"], f"{note}Job `{created['job_id']}` {created['status']}…", "", \
                    gr.Timer(active=True)

            def poll(current_job):
                if not current_job:
                    return gr.Markdown(), gr.Markdown(), gr.Timer(active=False)
                try:
                    job = client.get_job(current_job)
                except ApiError as exc:
                    return f"⚠️ {exc}", gr.Markdown(), gr.Timer(active=False)
                finished = job["status"] in views.FINISHED
                return views.job_markdown(job), views.job_results_markdown(job), gr.Timer(active=not finished)

            submit.click(start, [queries, time_range, language], [job_id, job_status, job_results, timer])
            timer.tick(poll, job_id, [job_status, job_results, timer])
        with gr.Tab("Events"):
            gr.Markdown("Browse events already stored in the database: no web search, no LLM calls, no cost. "
                        "Filter by date, IPTC keyword (includes the keywords below it), importance, location "
                        "and company, then select a row for its summary, keywords, places, companies and "
                        "article links.")
            event_ids = gr.State([])
            offset = gr.State(0)
            with gr.Row():
                since = gr.DateTime(label="From", include_time=False, type="string")
                until = gr.DateTime(label="To", include_time=False, type="string")
                keyword = gr.Dropdown(label="Keyword", choices=[("All keywords", "")], value="", filterable=True,
                                      info="Includes the keywords below it; counts are stored events", scale=2)
                importance = gr.Slider(0, 1, value=0, step=0.05, label="Minimum importance")
            with gr.Row():
                location = gr.Dropdown(label="Location", choices=[("All locations", "")], value="", filterable=True,
                                       info="A country includes its states and provinces")
                company = gr.Dropdown(label="Company", choices=[("All companies", "")], value="", filterable=True)
            with gr.Row():
                search = gr.Button("Search", variant="primary")
                newer = gr.Button("◀ Newer", size="sm")
                older = gr.Button("Older ▶", size="sm")
                refresh_keywords = gr.Button("Reload filters", size="sm")
            status = gr.Markdown()
            table = gr.Dataframe(headers=views.EVENT_COLUMNS, interactive=False, wrap=True,
                                 column_widths=["14%", "8%", "50%", "8%", "20%"])
            detail = gr.Markdown("Select an event to see its summary, keywords and articles.")

            def load_filters():
                dropdowns = []
                for fetch, choices in ((client.list_keywords, views.keyword_choices),
                                       (client.list_locations, views.location_choices),
                                       (client.list_companies, views.company_choices)):
                    try:
                        dropdowns.append(gr.Dropdown(choices=choices(fetch(used=True))))
                    except ApiError as exc:
                        gr.Warning(str(exc))
                        dropdowns.append(gr.Dropdown())
                return tuple(dropdowns)

            def load_events(since_value, until_value, keyword_value, importance_value, location_value,
                            company_value, page_offset):
                page_offset = max(0, page_offset)
                try:
                    events = client.list_events(
                        limit=PAGE_SIZE, offset=page_offset,
                        since=views.date_bound(since_value, end_of_day=False),
                        until=views.date_bound(until_value, end_of_day=True),
                        keyword=keyword_value or None, min_importance=importance_value or None,
                        location=location_value or None, company=company_value or None)
                except (ApiError, ValueError) as exc:
                    return [], [], page_offset, f"⚠️ {exc}"
                shown = (f"Events {page_offset + 1}–{page_offset + len(events)}" if events
                         else "No events match these filters.")
                return views.event_rows(events), [e["id"] for e in events], page_offset, shown

            filters = [since, until, keyword, importance, location, company]
            outputs = [table, event_ids, offset, status]
            dropdowns = [keyword, location, company]
            search.click(lambda *a: load_events(*a, 0), filters, outputs)
            older.click(lambda *a: load_events(*a[:-1], a[-1] + PAGE_SIZE), filters + [offset], outputs)
            newer.click(lambda *a: load_events(*a[:-1], a[-1] - PAGE_SIZE), filters + [offset], outputs)
            refresh_keywords.click(load_filters, None, dropdowns)

            def show_event(ids, evt: gr.SelectData):
                row = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
                if row is None or row >= len(ids):
                    return gr.Markdown()
                try:
                    return views.event_markdown(client.get_event(ids[row]))
                except ApiError as exc:
                    return f"⚠️ {exc}"

            table.select(show_event, event_ids, detail)
            demo.load(load_filters, None, dropdowns).then(lambda *a: load_events(*a, 0), filters, outputs)

    return demo


def main() -> None:
    # 127.0.0.1, not localhost: localhost can resolve to ::1, where another process may hold port 8000.
    client = TellMeClient(os.environ.get("TELLME_API_URL", "http://127.0.0.1:8000"))
    build_ui(client).launch(server_name=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"),
                            server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")))
