"""Phase 3: `init-keywords` is idempotent and embeds only new or changed topics."""

import pytest
from psycopg.rows import dict_row

from app.db.init_keywords_table import sync_keywords

pytestmark = pytest.mark.db


class CountingEmbed:
    def __init__(self):
        self.texts: list[str] = []

    def __call__(self, texts):
        self.texts += texts
        return [[1.0, 0.0] + [0.0] * 1022 for _ in texts]


def topics():
    return {
        "t:1": {"label": "Disaster", "definition": "d", "synonyms": ["Calamity"], "parent": None},
        "t:2": {"label": "Floods", "definition": "f", "synonyms": None, "parent": "t:1"},
        "t:3": {"label": "Drought", "definition": "g", "synonyms": [], "parent": "t:1"},
    }


def paths(conn):
    rows = conn.cursor(row_factory=dict_row).execute(
        "SELECT k.source_id, (SELECT string_agg(a.label, '>' ORDER BY nlevel(a.path)) FROM keywords a "
        "WHERE a.path @> k.path) AS path FROM keywords k").fetchall()
    return {r["source_id"]: r["path"] for r in rows}


def test_sync_inserts_then_does_nothing(app_db):
    embed = CountingEmbed()
    with app_db.connect() as conn:
        assert sync_keywords(conn, topics(), embed) == {"inserted": 3, "updated": 0, "embedded": 3, "unchanged": 0}
        assert paths(conn) == {"t:1": "Disaster", "t:2": "Disaster>Floods", "t:3": "Disaster>Drought"}
        embed.texts.clear()
        assert sync_keywords(conn, topics(), embed) == {"inserted": 0, "updated": 0, "embedded": 0, "unchanged": 3}
        assert embed.texts == []


def test_sync_reembeds_changed_topics_and_their_children(app_db):
    embed = CountingEmbed()
    with app_db.connect() as conn:
        sync_keywords(conn, topics(), embed)
        changed = topics()
        changed["t:1"]["label"] = "Disasters"  # in every child's embedding text too
        changed["t:3"]["parent"] = "t:2"  # moves under Floods
        embed.texts.clear()
        assert sync_keywords(conn, changed, embed) == {"inserted": 0, "updated": 3, "embedded": 3, "unchanged": 0}
        assert paths(conn) == {"t:1": "Disasters", "t:2": "Disasters>Floods", "t:3": "Disasters>Floods>Drought"}
        assert conn.execute("SELECT count(*) FROM keywords WHERE embedding IS NULL").fetchone()[0] == 0
