from datetime import UTC, datetime, timedelta

import pytest

from app.packages.collect_news import convert_relative_date

pytestmark = pytest.mark.characterization


@pytest.mark.parametrize(
    ("text", "delta"),
    [
        ("30 seconds ago", timedelta(seconds=30)),
        ("5 minutes ago", timedelta(minutes=5)),
        ("3 hours ago", timedelta(hours=3)),
        ("2 days ago", timedelta(days=2)),
        ("1 week ago", timedelta(weeks=1)),
        ("2 months ago", timedelta(days=60)),
        ("1 year ago", timedelta(days=365)),
    ],
)
def test_relative_text_becomes_now_minus_delta(text, delta):
    before = datetime.now(UTC)
    result = convert_relative_date(text)
    after = datetime.now(UTC)
    assert before - delta <= result <= after - delta


@pytest.mark.parametrize("text", ["yesterday", "2026-12-01", "5 fortnights ago"])
def test_unrecognised_text_gives_none(text):
    assert convert_relative_date(text) is None
