from datetime import UTC, datetime
from uuid import uuid4

from app.core.config import Settings
from app.core.mailer import mailer_from_settings, render_digest
from app.domain import Event


def test_render_digest_lists_titles_and_why():
    event = Event(id=uuid4(), title="Nvidia <beats>", summary="Revenue up.", importance_score=0.8,
                  published_at_range_start=datetime(2026, 12, 11, tzinfo=UTC),
                  published_at_range_end=datetime(2026, 12, 12, tzinfo=UTC))
    subject, text, html = render_digest({"username": "ana"}, [(event, 1.3, [{"type": "company", "label": "Nvidia",
                                                                            "how": "pinned"}])])
    assert subject == "TellMe: 1 event for you"
    assert "Nvidia <beats>" in text and "why: Nvidia" in text and "Revenue up." in text
    assert "Nvidia &lt;beats&gt;" in html  # escaped


def test_no_mailer_without_host_and_sender():
    assert mailer_from_settings(Settings(_env_file=None)) is None
    assert mailer_from_settings(Settings(_env_file=None, SMTP_HOST="smtp.x", SMTP_FROM="a@x.com")) is not None
