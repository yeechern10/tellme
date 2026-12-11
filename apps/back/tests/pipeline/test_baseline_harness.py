"""The baseline harness (tools/baseline.py) measures the real pipeline; here every external seam is faked."""

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from tests.pipeline.fakes import FakeEmbeddings, FakeTokenizer, topic_vector
from tests.pipeline.test_pipeline_characterization import ELECTION, FLOOD_1, FLOOD_2, OPINION
from tools import baseline

pytestmark = pytest.mark.db


def sample_from(results) -> dict:
    return {
        "name": "unit", "recorded_at": "2026-12-11T00:00:00+00:00", "query_list": ["riverside"],
        "time_range": "pd", "language": "en",
        "results": [{
            "title": r.title, "link": r.link, "snippet": r.content[:80], "published_at": r.published_at.isoformat(),
            "source": r.source, "article_language": "en", "article_type": "news_result",
            "content": r.content, "fetch_error": None,
        } for r in results],
    }


def test_sample_web_replays_search_and_fetch():
    web = baseline.SampleWeb(sample_from([FLOOD_1]))
    [article] = web.search("key", ["q"])
    assert (article.title, article.published_at) == (FLOOD_1.title, FLOOD_1.published_at)
    assert web.fetch(FLOOD_1.link, scraper=None) == (FLOOD_1.content, True)
    assert web.fetch("https://unknown", scraper=None)[1] is False


def test_prepare_baseline_db_copies_keyword_tree(pg_server):
    from tests.db_fixtures import create_database

    source = create_database(pg_server)
    with source.connect(autocommit=True) as conn:
        parent = conn.execute(
            "INSERT INTO keywords (label, synonyms, embedding) VALUES ('Disaster', '{}', %s::vector) RETURNING id",
            (str(topic_vector("")),),
        ).fetchone()[0]
        conn.execute(
            "INSERT INTO keywords (label, parent_id, synonyms, embedding) VALUES ('Floods', %s, '{}', %s::vector)",
            (parent, str(topic_vector("flood"))),
        )
        conn.execute("INSERT INTO articles (title, link) VALUES ('left behind', 'https://x')")

    target = baseline.prepare_baseline_db(source.conninfo, target_dbname=f"{source.dbname}_baseline")

    import psycopg

    with psycopg.connect(target) as conn:
        rows = conn.execute("SELECT label, path::text FROM keywords ORDER BY nlevel(path)").fetchall()
        assert [r[0] for r in rows] == ["Disaster", "Floods"]
        assert rows[1][1].startswith(rows[0][1] + ".")  # path rebuilt by the trigger, parent first
        assert conn.execute("SELECT count(*) FROM articles").fetchone()[0] == 0


def test_run_once_collects_metrics(app_db, monkeypatch):
    from tests.pipeline.fakes import FakeLLM
    from tests.pipeline.test_pipeline_characterization import Settings

    llm = FakeLLM()
    monkeypatch.setattr("app.llm.detect_event.get_llm_client", llm.client)
    monkeypatch.setattr("app.llm.match_keyword.get_llm_client", llm.client)
    monkeypatch.setattr(
        "app.llm.evaluation.llm_judger.get_llm_client", lambda **_: FakeListChatModel(responses=["0.75"])
    )
    with app_db.connect(autocommit=True) as conn:
        conn.execute(
            "INSERT INTO keywords (label, synonyms, embedding) VALUES ('Floods', '{}', %s::vector)",
            (str(topic_vector("flood")),),
        )
    settings = Settings(
        _env_file=None, BRAVE_SEARCH_API_KEY="test", DEEPSEEK_API_KEY="test",
        AGENT_SOURCE="deepseek", AGENT_MODEL="deepseek-flash", JUDGER_SOURCE="ollama", JUDGER_MODEL="gemma4:e4b",
    )

    m = baseline.run_once(sample_from([FLOOD_1, FLOOD_2, ELECTION, OPINION]), settings, FakeEmbeddings(),
                          FakeTokenizer(), logger=None)

    assert m.ok, m.error
    assert m.events == 2 and m.articles == 4
    assert m.attempts["article_event_grouping"] == [1]
    assert len(m.attempts["event_resolution"]) == 2
    assert m.stage_seconds["collect_article_pipeline"] > 0
    assert m.judger_scores["article_event_grouping_judger"] == [0.75]
    assert sum(len(v) for v in m.judger_scores.values()) == 7
    assert m.judger_failures == 0

    agg = baseline.aggregate([m])
    assert agg["failure_rate"] == 0.0
    assert agg["judger_overall_score"]["event_summary_judger"]["mean"] == 0.75
