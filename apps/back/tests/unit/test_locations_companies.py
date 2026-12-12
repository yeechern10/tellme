"""Company-name normalization, the summary output's entity fields, the ISO location list and the subscription
query cap."""

import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.db.init_locations_table import iso_locations
from app.domain.companies import normalize_company_name
from app.llm.outputs import EventSummaryAgentResult


@pytest.mark.parametrize(("name", "expected"), [
    ("NVIDIA Corp.", "nvidia"),
    ("Nvidia", "nvidia"),
    ("NVIDIA Corporation", "nvidia"),
    ("Anthropic PBC", "anthropic"),
    ("Alphabet Inc.", "alphabet"),
    ("Nestlé S.A.", "nestle"),
    ("AT&T Inc.", "at and t"),
    ("Petronas Holdings Sdn. Bhd.", "petronas"),
    ("Company", "company"),  # a name made only of suffix words keeps itself
    ("  ", ""),
])
def test_normalize_company_name(name, expected):
    assert normalize_company_name(name) == expected


BASE = {"event_title": "t", "summary": "s", "confidence_score": 0.5, "importance_score": 0.5}


def test_summary_output_without_entities_is_none():
    # Prompt v1.0.0 answers have no entity fields: stored entities are left alone.
    parsed = EventSummaryAgentResult.model_validate(BASE)
    assert parsed.locations is None and parsed.companies is None


def test_summary_output_with_entities():
    parsed = EventSummaryAgentResult.model_validate({
        **BASE,
        "locations": [{"country_code": "US", "subdivision_code": "US-CA", "name": "California"},
                      {"country_code": "MY", "name": "Malaysia"}],
        "companies": [{"name": "Nvidia", "aliases": ["NVIDIA Corp."], "ticker": "NVDA"}, {"name": "Anthropic"}],
    })
    assert parsed.locations[1].subdivision_code is None
    assert parsed.companies[1].aliases == [] and parsed.companies[1].ticker is None
    assert EventSummaryAgentResult.model_validate({**BASE, "locations": [], "companies": []}).locations == []
    with pytest.raises(ValidationError):
        EventSummaryAgentResult.model_validate({**BASE, "companies": [{"name": ""}]})


def test_iso_locations_flatten_subdivisions_to_their_country():
    locations = {loc["code"]: loc for loc in iso_locations()}
    assert locations["US"] == {"code": "US", "name": "United States", "kind": "country", "country_code": "US",
                               "parent_code": None, "subdivision_type": None}
    assert locations["US-CA"]["parent_code"] == "US" and locations["US-CA"]["name"] == "California"
    assert locations["GB-LND"]["parent_code"] == "GB"  # nested under England in ISO 3166-2
    assert locations["TW"]["name"] == "Taiwan"  # common name where pycountry has one
    kinds = [loc["kind"] for loc in iso_locations()]
    assert kinds == sorted(kinds)  # countries first: a subdivision's parent exists before it
    assert all(loc["parent_code"] in locations for loc in locations.values() if loc["parent_code"])


@pytest.mark.parametrize("value", [0, 21])
def test_subscription_max_queries_is_bounded_by_the_request_limit(value):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, SUBSCRIPTION_MAX_QUERIES=value)
    assert Settings(_env_file=None).SUBSCRIPTION_MAX_QUERIES == 20
