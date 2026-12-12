import pytest

from app.core.interest_import import EXPORT_PROMPT, parse_interests


def test_parse_interests():
    text = "```\nTELLME-INTERESTS v1\nCompanies: Nvidia; TSMC ; nvidia;\nlocations: Malaysia\n\nfoo: bar\ntopics: chips\n```"
    assert parse_interests(text) == {"companies": ["Nvidia", "TSMC"], "locations": ["Malaysia"], "topics": ["chips"]}


def test_parse_requires_header():
    with pytest.raises(ValueError):
        parse_interests("companies: Nvidia")


def test_parse_caps_each_list_at_50():
    text = "TELLME-INTERESTS v1\ntopics: " + "; ".join(f"t{i}" for i in range(60))
    assert len(parse_interests(text)["topics"]) == 50


def test_export_prompt_names_the_format():
    assert "TELLME-INTERESTS v1" in EXPORT_PROMPT and "companies:" in EXPORT_PROMPT
