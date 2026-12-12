"""Location sync and company identity: one company per normalized name or alias, also under concurrent upserts."""

import threading

import pytest
from psycopg.rows import dict_row

from app.db.init_locations_table import sync_locations
from app.db.insert_record import find_company, upsert_company

pytestmark = pytest.mark.db

TINY = [
    {"code": "US", "name": "United States", "kind": "country", "country_code": "US", "parent_code": None,
     "subdivision_type": None},
    {"code": "US-CA", "name": "California", "kind": "subdivision", "country_code": "US", "parent_code": "US",
     "subdivision_type": "State"},
    {"code": "MY", "name": "Malaysia", "kind": "country", "country_code": "MY", "parent_code": None,
     "subdivision_type": None},
]


def test_sync_locations_is_idempotent(fresh_db):
    with fresh_db.connect() as conn:
        # Subdivision listed first: the sync writes countries before subdivisions.
        assert sync_locations(conn, [TINY[1], TINY[0], TINY[2]]) == {"inserted": 3, "updated": 0, "unchanged": 0}
        assert sync_locations(conn, TINY) == {"inserted": 0, "updated": 0, "unchanged": 3}
        renamed = [*TINY[:2], {**TINY[2], "name": "Malaysia (MY)"}]
        assert sync_locations(conn, renamed) == {"inserted": 0, "updated": 1, "unchanged": 2}
        assert conn.execute("SELECT name FROM locations WHERE code = 'MY'").fetchone()[0] == "Malaysia (MY)"


def cursor_of(conn):
    return conn.cursor(row_factory=dict_row)


def test_upsert_matches_by_normalized_name_then_alias(fresh_db):
    with fresh_db.connect() as conn:
        cur = cursor_of(conn)
        nvidia = upsert_company(cur, "Nvidia", ["NVIDIA Corp.", "Team Green"], "nvda")
        assert (nvidia.name, nvidia.normalized_name, nvidia.ticker) == ("Nvidia", "nvidia", "NVDA")
        assert nvidia.aliases == ["Team Green"]  # 'NVIDIA Corp.' normalizes to the name itself
        assert upsert_company(cur, "NVIDIA Corporation").id == nvidia.id
        assert upsert_company(cur, "team green").id == nvidia.id  # an alias resolves to its company
        assert find_company(cur, "Team-Green").id == nvidia.id
        assert find_company(cur, "AMD") is None
        assert conn.execute("SELECT count(*) FROM companies").fetchone()[0] == 1
        with pytest.raises(ValueError):
            upsert_company(cur, "!!!")


def test_alias_owned_by_another_company_is_not_attached(fresh_db):
    with fresh_db.connect() as conn:
        cur = cursor_of(conn)
        meta = upsert_company(cur, "Meta", ["Facebook"])
        upsert_company(cur, "Alphabet")
        # An alias that is another company's alias, or another company's name ('Meta Inc.' -> 'meta'), is skipped.
        alphabet = upsert_company(cur, "Alphabet", ["Facebook", "Meta Inc.", "Google"])
        assert alphabet.aliases == ["Google"]
        assert find_company(cur, "Facebook").id == meta.id
        # A new canonical name that is already another company's alias resolves to that company.
        assert upsert_company(cur, "Google LLC").id == alphabet.id
        assert conn.execute("SELECT count(*) FROM companies").fetchone()[0] == 2


def test_an_alias_shared_by_two_companies_fails_clearly(fresh_db):
    with fresh_db.connect() as conn:
        for name in ("one", "two"):  # bypasses upsert_company, which never lets this happen
            conn.execute("INSERT INTO companies (name, normalized_name, aliases, normalized_aliases) "
                         "VALUES (%s, %s, '{Shared}', '{shared}')", (name, name))
        with pytest.raises(LookupError):
            find_company(cursor_of(conn), "Shared")
        with pytest.raises(LookupError):
            upsert_company(cursor_of(conn), "Shared")


def test_ticker_is_kept_unless_empty(fresh_db):
    with fresh_db.connect() as conn:
        cur = cursor_of(conn)
        assert upsert_company(cur, "Anthropic").ticker is None
        assert upsert_company(cur, "Anthropic", ticker="ANTH").ticker == "ANTH"
        assert upsert_company(cur, "Anthropic", ticker="OTHER").ticker == "ANTH"


def test_concurrent_upserts_create_one_company_and_no_shared_alias(fresh_db):
    barrier = threading.Barrier(6)
    ids, errors = [], []

    def worker(name, aliases):
        try:
            with fresh_db.connect() as conn:
                barrier.wait()
                ids.append((name, upsert_company(cursor_of(conn), name, aliases).id))
        except Exception as e:  # noqa: BLE001 - reported by the assertion below
            errors.append(e)

    jobs = [("Nvidia", ["Green"]), ("NVIDIA Corp", []), ("nvidia inc.", ["Green"]),
            ("AMD", ["Green"]), ("Advanced Micro Devices", []), ("amd", [])]
    threads = [threading.Thread(target=worker, args=job) for job in jobs]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    with fresh_db.connect() as conn:
        rows = conn.execute("SELECT normalized_name, normalized_aliases FROM companies").fetchall()
    assert sorted(r[0] for r in rows) == ["advanced micro devices", "amd", "nvidia"]  # no duplicates
    assert len({i for n, i in ids if n.lower().startswith("nvidia")}) == 1
    assert len([r[0] for r in rows if "green" in r[1]]) == 1  # 'Green' went to whichever came first, only it
