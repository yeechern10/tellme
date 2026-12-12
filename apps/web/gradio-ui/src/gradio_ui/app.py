"""TellMe UI: accounts, subscriptions and a personal feed; browse stored events; start builds through the job API.

The session (`{token, user}`) lives in the browser's local storage (`gr.BrowserState`, encrypted with the UI's
secret) so a reload stays logged in. The token is a credential: it is never rendered or logged, it is dropped on
logout and on any 401, and account controls stay hidden until the API has confirmed it. This assumes a trusted
browser profile used by one person.
"""

import os
import secrets
from typing import Optional

import gradio as gr

from . import views
from .client import ApiError, AuthError, TellMeClient

POLL_SECONDS = 3
PAGE_SIZE = 25
SESSION_ENDED = "Your session ended. Log in again on the Account tab."
NEEDS_LOGIN = "Log in or sign up on the **Account** tab first."


def build_ui(client: TellMeClient, session_secret: Optional[str] = None) -> gr.Blocks:
    with gr.Blocks(title="TellMe") as demo:
        gr.Markdown(f"# TellMe\nNews events from the TellMe API at `{client.base_url}`.")
        stored = gr.BrowserState(None, storage_key="tellme-session", secret=session_secret or secrets.token_hex(32))
        session = gr.State(None)  # set only after the API confirmed the stored token
        checking = gr.Markdown("Checking your session…")

        # ------------------------------------------------------------------ Account
        with gr.Tab("Account"):
            account_msg = gr.Markdown()
            with gr.Group(visible=False) as logged_out_box:
                with gr.Row():
                    with gr.Column():
                        gr.Markdown("### Log in")
                        login_name = gr.Textbox(label="Username", max_lines=1)
                        login_password = gr.Textbox(label="Password", type="password", max_lines=1)
                        login_button = gr.Button("Log in", variant="primary")
                    with gr.Column():
                        gr.Markdown("### Sign up")
                        signup_name = gr.Textbox(label="Username", max_lines=1,
                                                 info="3–32 characters: letters, digits, '.', '_', '-'")
                        signup_password = gr.Textbox(label="Password", type="password", max_lines=1,
                                                     info="8–128 characters")
                        signup_confirm = gr.Textbox(label="Repeat password", type="password", max_lines=1)
                        signup_country = gr.Dropdown(label="Country (optional)", choices=[("Not set", "")],
                                                     value="", filterable=True)
                        signup_language = gr.Textbox(label="Language (optional)", value="en", max_lines=1)
                        signup_button = gr.Button("Sign up")
            with gr.Group(visible=False) as logged_in_box:
                account_md = gr.Markdown()
                logout_button = gr.Button("Log out", size="sm")
                with gr.Accordion("Profile", open=False):
                    profile_name = gr.Textbox(label="Username", max_lines=1)
                    profile_country = gr.Dropdown(label="Country", choices=[("Not set", "")], value="",
                                                  filterable=True)
                    profile_language = gr.Textbox(label="Language", max_lines=1)
                    profile_save = gr.Button("Save profile")
                with gr.Accordion("Change password", open=False):
                    current_password = gr.Textbox(label="Current password", type="password", max_lines=1)
                    new_password = gr.Textbox(label="New password", type="password", max_lines=1)
                    new_confirm = gr.Textbox(label="Repeat new password", type="password", max_lines=1)
                    password_button = gr.Button("Change password")
                    gr.Markdown("Your other sessions are logged out; this one stays.")
                with gr.Accordion("Delete account", open=False):
                    delete_confirm = gr.Checkbox(label="Delete my account, subscriptions and sessions for good")
                    delete_button = gr.Button("Delete account", variant="stop")

        # ------------------------------------------------------------------ My feed
        with gr.Tab("My feed"):
            feed_note = gr.Markdown(NEEDS_LOGIN, visible=False)
            with gr.Group(visible=False) as feed_box:
                gr.Markdown("Stored events matching what you follow, newest first. Select a row for details.")
                feed_ids = gr.State([])
                feed_offset = gr.State(0)
                with gr.Row():
                    feed_refresh = gr.Button("Refresh", variant="primary", size="sm")
                    feed_newer = gr.Button("◀ Newer", size="sm")
                    feed_older = gr.Button("Older ▶", size="sm")
                feed_status = gr.Markdown()
                feed_table = gr.Dataframe(headers=views.FEED_COLUMNS, interactive=False, wrap=True,
                                          column_widths=["12%", "7%", "38%", "7%", "16%", "20%"])
                feed_detail = gr.Markdown()

        # ------------------------------------------------------------------ My subscriptions
        with gr.Tab("My subscriptions"):
            subs_note = gr.Markdown(NEEDS_LOGIN, visible=False)
            with gr.Group(visible=False) as subs_box:
                subs_md = gr.Markdown()
                with gr.Row():
                    follow_keyword = gr.Dropdown(label="Follow a keyword", choices=[], filterable=True, scale=3,
                                                 info="Includes the keywords below it")
                    follow_keyword_button = gr.Button("Follow", size="sm", scale=1)
                    unfollow_keyword = gr.Dropdown(label="Unfollow a keyword", choices=[], scale=3)
                    unfollow_keyword_button = gr.Button("Unfollow", size="sm", scale=1)
                with gr.Row():
                    follow_location = gr.Dropdown(label="Follow a place", choices=[], filterable=True, scale=3,
                                                  info="A country includes its states and provinces")
                    follow_location_button = gr.Button("Follow", size="sm", scale=1)
                    unfollow_location = gr.Dropdown(label="Unfollow a place", choices=[], scale=3)
                    unfollow_location_button = gr.Button("Unfollow", size="sm", scale=1)
                with gr.Row():
                    follow_company = gr.Textbox(label="Follow a company", max_lines=1, scale=3,
                                                placeholder="Anthropic", info="Created if no event names it yet")
                    follow_company_button = gr.Button("Follow", size="sm", scale=1)
                    unfollow_company = gr.Dropdown(label="Unfollow a company", choices=[], scale=3)
                    unfollow_company_button = gr.Button("Unfollow", size="sm", scale=1)

        # ------------------------------------------------------------------ Build
        with gr.Tab("Build"):
            build_note = gr.Markdown(NEEDS_LOGIN + " Builds are paid, so they need an account.", visible=False)
            with gr.Group(visible=False) as build_box:
                gr.Markdown("Starts a build through `POST /v1/jobs`. **Each build calls paid search and LLM APIs "
                            "and writes to the database**; keep the query list short.")
                queries = gr.Textbox(label="Queries, one per line", lines=4,
                                     placeholder="central bank interest rates")
                with gr.Row():
                    time_range = gr.Radio(views.TIME_RANGES, value="pd", label="Time range")
                    language = gr.Textbox(value="en", label="Language", max_lines=1)
                with gr.Row():
                    submit = gr.Button("Start build", variant="primary")
                    submit_subscriptions = gr.Button("Build from the companies and places I follow")
            job_id = gr.State(None)
            job_status = gr.Markdown()
            job_results = gr.Markdown()
            timer = gr.Timer(POLL_SECONDS, active=False)

        # ------------------------------------------------------------------ Events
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

        # ================================================================== session plumbing
        view_components = [checking, logged_out_box, logged_in_box, feed_note, feed_box, subs_note, subs_box,
                           build_note, build_box, account_md]
        session_outputs = [session, stored, *view_components]

        def view(sess: Optional[dict]) -> list:
            on = sess is not None
            return [gr.update(visible=False), gr.update(visible=not on), gr.update(visible=on),
                    gr.update(visible=not on), gr.update(visible=on), gr.update(visible=not on),
                    gr.update(visible=on), gr.update(visible=not on), gr.update(visible=on),
                    views.account_markdown(sess["user"]) if on else ""]

        def signed(sess: Optional[dict]) -> list:
            """Values for session_outputs: the session in memory and in the browser, and what is visible."""
            return [sess, sess, *view(sess)]

        unchanged = [gr.update()] * len(session_outputs)

        def guarded(fn, n_outputs: int):
            """Run `fn(sess, *inputs)` for a logged-in user. A 401 ends the session; other API errors warn."""
            def run(sess, *inputs):
                skip = [gr.update()] * n_outputs
                if not sess:  # nothing to do; leave a stored session alone (the API may be down)
                    return (*skip, *unchanged)
                try:
                    result = fn(sess, *inputs)
                except AuthError:
                    gr.Warning(SESSION_ENDED)
                    return (*skip, *signed(None))
                except ApiError as exc:
                    gr.Warning(str(exc))
                    return (*skip, *unchanged)
                return (*(result if isinstance(result, tuple) else (result,)), *unchanged)
            return run

        def restore(saved):
            """On page load: show account controls only once the API accepts the stored token."""
            if not saved or not saved.get("token"):
                return signed(None)
            try:
                user = client.me(saved["token"])
            except AuthError:
                return signed(None)  # expired or revoked: forget it
            except ApiError as exc:
                gr.Warning(str(exc))
                return [None, gr.update(), *view(None)]  # API down: keep the stored session for later
            return signed({"token": saved["token"], "user": user})

        # ------------------------------------------------------------------ account handlers
        def do_login(username, password):
            if not username.strip() or not password:
                return "Enter your username and password.", gr.update(), *unchanged
            try:
                opened = client.login(username.strip(), password)
            except AuthError as exc:
                return f"⚠️ {exc}", "", *signed(None)
            except ApiError as exc:
                return f"⚠️ {exc}", "", *unchanged
            return "", "", *signed({"token": opened["token"], "user": opened["user"]})

        def do_signup(username, password, confirm, country, user_language):
            if password != confirm:
                return "⚠️ The passwords do not match.", *unchanged
            try:
                opened = client.signup(username.strip(), password, country or None, user_language.strip() or None)
            except ApiError as exc:
                return f"⚠️ {exc}", *unchanged
            return f"Welcome, **{opened['user']['username']}**.", *signed({"token": opened["token"],
                                                                         "user": opened["user"]})

        def do_logout(sess):
            if sess:
                try:
                    client.logout(sess["token"])
                except ApiError:
                    pass  # the session is dropped here either way
            return "Logged out.", [], [], "", *signed(None)

        def fill_profile(sess):
            if not sess:
                return gr.update(), gr.update(), gr.update()
            user = sess["user"]
            return user["username"], user.get("country_code") or "", user.get("user_language") or ""

        def save_profile(sess, username, country, user_language):
            if not sess:
                return gr.update(), *signed(None)
            try:
                user = client.update_user(sess["token"], sess["user"]["id"], username=username.strip(),
                                          country_code=country or None,
                                          user_language=user_language.strip() or None)
            except AuthError:
                gr.Warning(SESSION_ENDED)
                return "", *signed(None)
            except ApiError as exc:
                return f"⚠️ {exc}", *unchanged
            return "Profile saved.", *signed({"token": sess["token"], "user": user})

        def change_password(sess, current, new, confirm):
            if new != confirm:
                return "⚠️ The new passwords do not match."
            client.change_password(sess["token"], sess["user"]["id"], current, new)
            return "Password changed. Your other sessions were logged out."

        def delete_account(sess, confirmed):
            if not sess:
                return gr.update(), *signed(None)
            if not confirmed:
                return "Tick the box to confirm.", *unchanged
            try:
                client.delete_user(sess["token"], sess["user"]["id"])
            except AuthError:
                gr.Warning(SESSION_ENDED)
                return "", *signed(None)
            except ApiError as exc:
                return f"⚠️ {exc}", *unchanged
            return "Your account was deleted.", *signed(None)

        # ------------------------------------------------------------------ subscriptions handlers
        def refresh_subscriptions(sess):
            choices = views.subscription_choices(subs := client.get_subscriptions(sess["token"], sess["user"]["id"]))
            return (views.subscriptions_markdown(subs),
                    gr.Dropdown(choices=choices["keywords"], value=None),
                    gr.Dropdown(choices=choices["locations"], value=None),
                    gr.Dropdown(choices=choices["companies"], value=None))

        def change(action):
            def run(sess, value):
                if value:
                    action(sess["token"], sess["user"]["id"], value.strip() if isinstance(value, str) else value)
                return refresh_subscriptions(sess)
            return run

        subs_outputs = [subs_md, unfollow_keyword, unfollow_location, unfollow_company]

        # ------------------------------------------------------------------ feed handlers
        def load_feed(sess, page_offset):
            page_offset = max(0, page_offset)
            events = client.get_feed(sess["token"], sess["user"]["id"], limit=PAGE_SIZE, offset=page_offset)
            if events:
                shown = f"Events {page_offset + 1}–{page_offset + len(events)}"
            elif page_offset:
                shown = "No more events. Use ◀ Newer to go back."
            else:
                shown = "Your feed is empty: follow keywords, places or companies on **My subscriptions**."
            return views.feed_rows(events), [e["id"] for e in events], page_offset, shown

        feed_outputs = [feed_table, feed_ids, feed_offset, feed_status]

        def show_feed_event(ids, evt: gr.SelectData):
            row = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
            if row is None or row >= len(ids):
                return gr.Markdown()
            try:
                return views.event_markdown(client.get_event(ids[row]))
            except ApiError as exc:
                return f"⚠️ {exc}"

        # ------------------------------------------------------------------ build handlers
        def started(created):
            note = ("" if created["status"] == "queued"
                    else "The same request is already running; following that job.\n\n")
            return created["job_id"], f"{note}Job `{created['job_id']}` {created['status']}…", "", \
                gr.Timer(active=True)

        def start(sess, text, time_range_value, language_value):
            query_list = views.parse_queries(text)
            if not query_list:
                return None, "Enter at least one query.", "", gr.Timer(active=False)
            return started(client.submit_job(query_list, time_range_value, language_value.strip() or "en",
                                             token=sess["token"]))

        def start_subscriptions(sess, time_range_value, language_value):
            return started(client.submit_subscription_job(time_range_value, language_value.strip() or "en",
                                                          sess["token"]))

        def poll(current_job):
            if not current_job:
                return gr.Markdown(), gr.Markdown(), gr.Timer(active=False)
            try:
                job = client.get_job(current_job)
            except ApiError as exc:
                return f"⚠️ {exc}", gr.Markdown(), gr.Timer(active=False)
            finished = job["status"] in views.FINISHED
            return views.job_markdown(job), views.job_results_markdown(job), gr.Timer(active=not finished)

        build_outputs = [job_id, job_status, job_results, timer]

        # ------------------------------------------------------------------ events tab handlers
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

        def load_pickers():
            """Everything that can be followed, and the country lists of the profile forms."""
            try:
                keywords, locations = client.list_keywords(used=False), client.list_all_locations()
            except ApiError as exc:
                gr.Warning(str(exc))
                return gr.Dropdown(), gr.Dropdown(), gr.Dropdown(), gr.Dropdown()
            countries = views.country_choices(locations)
            return (gr.Dropdown(choices=views.follow_keyword_choices(keywords)),
                    gr.Dropdown(choices=views.follow_location_choices(locations)),
                    gr.Dropdown(choices=countries), gr.Dropdown(choices=countries))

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

        def show_event(ids, evt: gr.SelectData):
            row = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
            if row is None or row >= len(ids):
                return gr.Markdown()
            try:
                return views.event_markdown(client.get_event(ids[row]))
            except ApiError as exc:
                return f"⚠️ {exc}"

        # ================================================================== wiring
        def after_login(event):
            """Once a session is set: fill the profile form, subscriptions and feed."""
            (event.then(fill_profile, session, [profile_name, profile_country, profile_language])
                  .then(guarded(refresh_subscriptions, 4), session, subs_outputs + session_outputs)
                  .then(guarded(lambda s: load_feed(s, 0), 4), session, feed_outputs + session_outputs))

        after_login(demo.load(restore, stored, session_outputs))
        demo.load(load_pickers, None, [follow_keyword, follow_location, signup_country, profile_country])

        after_login(login_button.click(do_login, [login_name, login_password],
                                       [account_msg, login_password, *session_outputs]))
        after_login(signup_button.click(do_signup, [signup_name, signup_password, signup_confirm, signup_country,
                                                    signup_language], [account_msg, *session_outputs]))
        logout_button.click(do_logout, session, [account_msg, feed_table, feed_ids, subs_md, *session_outputs])
        profile_save.click(save_profile, [session, profile_name, profile_country, profile_language],
                           [account_msg, *session_outputs])
        password_button.click(guarded(change_password, 1), [session, current_password, new_password, new_confirm],
                              [account_msg, *session_outputs]) \
            .then(lambda: ("", "", ""), None, [current_password, new_password, new_confirm])
        delete_button.click(delete_account, [session, delete_confirm], [account_msg, *session_outputs])

        for button, picker, action in (
                (follow_keyword_button, follow_keyword, client.subscribe_keyword),
                (unfollow_keyword_button, unfollow_keyword, client.unsubscribe_keyword),
                (follow_location_button, follow_location, client.subscribe_location),
                (unfollow_location_button, unfollow_location, client.unsubscribe_location),
                (follow_company_button, follow_company, client.subscribe_company),
                (unfollow_company_button, unfollow_company, client.unsubscribe_company)):
            button.click(guarded(change(action), 4), [session, picker], subs_outputs + session_outputs)

        feed_refresh.click(guarded(lambda s: load_feed(s, 0), 4), session, feed_outputs + session_outputs)
        feed_older.click(guarded(lambda s, o: load_feed(s, o + PAGE_SIZE), 4), [session, feed_offset],
                         feed_outputs + session_outputs)
        feed_newer.click(guarded(lambda s, o: load_feed(s, o - PAGE_SIZE), 4), [session, feed_offset],
                         feed_outputs + session_outputs)
        feed_table.select(show_feed_event, feed_ids, feed_detail)

        submit.click(guarded(start, 4), [session, queries, time_range, language], build_outputs + session_outputs)
        submit_subscriptions.click(guarded(start_subscriptions, 4), [session, time_range, language],
                                   build_outputs + session_outputs)
        timer.tick(poll, job_id, [job_status, job_results, timer])

        filters = [since, until, keyword, importance, location, company]
        outputs = [table, event_ids, offset, status]
        dropdowns = [keyword, location, company]
        search.click(lambda *a: load_events(*a, 0), filters, outputs)
        older.click(lambda *a: load_events(*a[:-1], a[-1] + PAGE_SIZE), filters + [offset], outputs)
        newer.click(lambda *a: load_events(*a[:-1], a[-1] - PAGE_SIZE), filters + [offset], outputs)
        refresh_keywords.click(load_filters, None, dropdowns)
        table.select(show_event, event_ids, detail)
        demo.load(load_filters, None, dropdowns).then(lambda *a: load_events(*a, 0), filters, outputs)

    return demo


def main() -> None:
    # 127.0.0.1, not localhost: localhost can resolve to ::1, where another process may hold port 8000.
    client = TellMeClient(os.environ.get("TELLME_API_URL", "http://127.0.0.1:8000"))
    # A fixed secret keeps browser sessions across UI restarts; without one they last until the UI restarts.
    build_ui(client, session_secret=os.environ.get("TELLME_UI_SECRET")).launch(
        server_name=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"),
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")))
