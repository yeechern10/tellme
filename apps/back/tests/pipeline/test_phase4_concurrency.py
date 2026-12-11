"""Phase 4 target behaviour: events are processed concurrently and in isolation; builds don't block the loop."""

import inspect
import threading

import pytest

from app.llm.outputs import EventSummaryAgentResult
from tests.pipeline.test_pipeline_characterization import ELECTION, FLOOD_1, FLOOD_2, by_title, run

pytestmark = [pytest.mark.db, pytest.mark.target]


def test_events_are_summarized_concurrently(app_db, keywords, settings, fakes):
    web, llm = fakes
    settings.EVENT_CONCURRENCY = 4
    threads, lock = set(), threading.Lock()
    both_started = threading.Barrier(2, timeout=5)  # fails unless two summaries run at the same time

    def summary(answer):
        with lock:
            threads.add(threading.current_thread().name)
        both_started.wait()
        return answer

    llm.overrides[EventSummaryAgentResult] = summary
    events = by_title(run(settings, web, [FLOOD_1, FLOOD_2, ELECTION]))
    assert set(events) == {"Flood event", "Election event"}
    assert len(threads) == 2


def test_one_failed_event_does_not_fail_the_build(app_db, keywords, settings, fakes):
    web, llm = fakes
    settings.EVENT_CONCURRENCY = 1  # so llm.calls[-1] is this event's call

    def summary(answer):
        if "Election" in llm.calls[-1].user_text:
            raise ValueError("model returned garbage")
        return answer

    llm.overrides[EventSummaryAgentResult] = summary
    events = by_title(run(settings, web, [FLOOD_1, FLOOD_2, ELECTION]))
    assert set(events) == {"Flood event"}  # the election event is logged and left out
    with app_db.connect() as conn:
        titles = {r[0] for r in conn.execute("SELECT title FROM events").fetchall()}
    assert titles == {"Flood event"}  # nothing half-written for the failed event


def test_build_endpoint_runs_in_the_threadpool():
    from app.api.v1.events import build_events

    # FastAPI runs a plain def in its threadpool; an async def would block the event loop (and /health)
    # for the whole build.
    assert not inspect.iscoroutinefunction(inspect.unwrap(build_events))
    assert not inspect.iscoroutinefunction(build_events)
