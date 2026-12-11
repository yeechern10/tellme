"""Phase 6 target behaviour across the pipeline."""

import pytest
from fastapi import BackgroundTasks

from app.llm import summary
from tests.pipeline.test_pipeline_characterization import FLOOD_1, FLOOD_2, run

pytestmark = [pytest.mark.db, pytest.mark.target]


def test_a_summary_over_several_batches_is_judged_once(app_db, keywords, settings, fakes, monkeypatch):
    real = summary.get_contents
    monkeypatch.setattr(summary, "get_contents",
                        lambda **kw: [[item] for batch in real(**kw) for item in batch])  # one article per call
    web, _ = fakes
    tasks = BackgroundTasks()
    run(settings, web, [FLOOD_1, FLOOD_2], background_tasks=tasks)
    judgers = [t.kwargs["judger_name"] for t in tasks.tasks]
    assert judgers.count("event_summary_judger") == 1  # two summary calls, one judgement of the final summary
