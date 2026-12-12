"""Summary prompt v1.1.0: the summary step stores each event's locations and companies."""

import json
from dataclasses import replace

import pytest

from app.db.init_locations_table import sync_locations
from app.llm.outputs import EventSummaryAgentResult
from tests.pipeline.fakes import UUID_RE
from tests.pipeline.test_pipeline_characterization import (ELECTION, FLOOD_1, FLOOD_2, FLOOD_3, assert_no_db_uuids_sent,
                                                           by_title, db_ids, run)

pytestmark = pytest.mark.db


@pytest.fixture
def locations(app_db):
    with app_db.connect() as conn:
        sync_locations(conn, [
            {"code": "US", "name": "United States", "kind": "country", "country_code": "US", "parent_code": None,
             "subdivision_type": None},
            {"code": "US-CA", "name": "California", "kind": "subdivision", "country_code": "US",
             "parent_code": "US", "subdivision_type": "State"},
            {"code": "MY", "name": "Malaysia", "kind": "country", "country_code": "MY", "parent_code": None,
             "subdivision_type": None},
        ])


def stored_entities(app_db, event_id) -> tuple[set[str], set[str]]:
    with app_db.connect() as conn:
        codes = {r[0] for r in conn.execute("SELECT location_code FROM event_locations WHERE event_id = %s",
                                            (event_id,))}
        names = {r[0] for r in conn.execute("""SELECT c.name FROM event_companies ec JOIN companies c
                                               ON c.id = ec.company_id WHERE ec.event_id = %s""", (event_id,))}
    return codes, names


def test_summary_stores_locations_and_companies(app_db, keywords, locations, settings, fakes):
    web, llm = fakes
    flood = replace(FLOOD_1, content=FLOOD_1.content + " loc:US-CA co:Acme")
    flood_2 = replace(FLOOD_2, content=FLOOD_2.content + " loc:US-ZZ loc:XX co:Acme")  # unknown codes
    events = by_title(run(settings, web, [flood, flood_2, ELECTION]))

    # US-ZZ is not a subdivision: it falls back to its country. XX is unknown: dropped.
    event = events["Flood event"]
    assert stored_entities(app_db, event.id) == ({"US-CA", "US"}, {"Acme"})
    assert set(event.locations) == {"US-CA", "US"}
    assert stored_entities(app_db, events["Election event"].id) == (set(), set())
    with app_db.connect() as conn:
        # The fake model's alias 'Acme Inc.' normalizes to the name itself, so it is not stored as an alias.
        assert conn.execute("SELECT aliases FROM companies WHERE name = 'Acme'").fetchone()[0] == []
        assert conn.execute("SELECT count(*) FROM companies").fetchone()[0] == 1  # one Acme for both mentions
    assert_no_db_uuids_sent(llm, db_ids(app_db))
    assert not any(UUID_RE.search(c.text) for c in llm.calls)


def test_second_run_sends_current_entities_and_replaces_them(app_db, keywords, locations, settings, fakes):
    web, llm = fakes
    first = by_title(run(settings, web, [replace(FLOOD_1, content=FLOOD_1.content + " loc:US-CA co:Acme"),
                                         FLOOD_2]))
    flood_id = first["Flood event"].id
    llm.calls.clear()

    # The model drops California and Acme and names Malaysia instead: the stored lists follow it.
    llm.overrides[EventSummaryAgentResult] = lambda answer: {
        **answer, "locations": [{"country_code": "MY", "subdivision_code": None, "name": "Malaysia"}],
        "companies": [{"name": "Globex"}]}
    run(settings, web, [FLOOD_3])

    (call,) = llm.calls_for(EventSummaryAgentResult)
    event_input = json.loads(call.user_text)["event"]
    assert event_input["current_locations"] == [
        {"country_code": "US", "subdivision_code": "US-CA", "name": "California"}]
    assert event_input["current_companies"] == [{"name": "Acme"}]
    assert stored_entities(app_db, flood_id) == ({"MY"}, {"Globex"})
    assert_no_db_uuids_sent(llm, db_ids(app_db))


def test_answer_without_entities_leaves_them_alone(app_db, keywords, locations, settings, fakes):
    # A v1.0.0 answer (no locations/companies fields) must not wipe what is stored.
    web, llm = fakes
    first = by_title(run(settings, web, [replace(FLOOD_1, content=FLOOD_1.content + " loc:US co:Acme")]))
    llm.overrides[EventSummaryAgentResult] = lambda answer: {
        k: v for k, v in answer.items() if k not in ("locations", "companies")}
    run(settings, web, [FLOOD_3])
    assert stored_entities(app_db, first["Flood event"].id) == ({"US"}, {"Acme"})
