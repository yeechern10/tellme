"""baseline_langfuse.article_outcomes reads what the pipeline did with each sample article."""

import pytest

from tools.baseline_langfuse import article_outcomes

pytestmark = pytest.mark.db


def test_article_outcomes_reports_event_links_discards_and_missing_articles(fresh_db):
    with fresh_db.connect() as conn:
        a, _ = (conn.execute("INSERT INTO articles (title, link, content_status, discarded) "
                             "VALUES (%s, %s, 'completed', %s) RETURNING id", (t, link, d)).fetchone()[0]
                for t, link, d in (("A", "http://a", False), ("B", "http://b", True)))
        event = conn.execute("INSERT INTO events (title) VALUES ('E') RETURNING id").fetchone()[0]
        conn.execute("INSERT INTO event_article_relationships (event_id, article_id) VALUES (%s, %s)", (event, a))
        out = article_outcomes(conn, ["http://a", "http://b", "http://zzz"])
    assert out["http://a"] == {"in_events": 1, "discarded": False, "content_status": "completed"}
    assert out["http://b"]["in_events"] == 0 and out["http://b"]["discarded"] is True
    assert out["http://zzz"] == {"in_events": 0, "discarded": False, "content_status": None}
