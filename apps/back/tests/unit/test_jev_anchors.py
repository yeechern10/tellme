import pytest

from tools.jev_experiment.anchors import INCLUDED, UnsupportedRubric, anchors_for, is_included, parse_anchors
from tools.jev_experiment.metrics import LEVELS

INCLUDED_PAIRS = [(judger, version) for judger, versions in INCLUDED.items() for version in versions]


def test_every_pipeline_judger_is_audited():
    assert set(INCLUDED) == {
        "article_event_grouping_judger", "event_resolution_judger", "event_summary_judger",
        "event_keyword_matching_judger", "uncertain_resolution_judger",
    }


@pytest.mark.parametrize("judger, version", INCLUDED_PAIRS)
def test_included_versions_define_exactly_the_six_levels(judger, version):
    anchors = anchors_for(judger, version)
    assert sorted(anchors) == sorted(LEVELS)
    assert all(text.strip() for text in anchors.values())
    assert anchors[0.0].startswith("invalid, empty, or unrelated output")
    assert anchors[1.0].startswith("no material issues")


def test_keyword_relevance_scale_is_not_mistaken_for_the_overall_anchors():
    anchors = anchors_for("event_keyword_matching_judger", "v3.0.0")
    assert anchors[0.0] != "unrelated"
    assert "precisely describes" not in anchors[1.0]


def test_excluded_versions_are_refused():
    assert not is_included("event_summary_judger", "v2.0.0")
    assert not is_included("chat_judger", "v1.0.0")
    with pytest.raises(UnsupportedRubric):
        anchors_for("event_summary_judger", "v2.0.0")


def test_rubric_without_the_six_levels_is_refused():
    with pytest.raises(UnsupportedRubric):
        parse_anchors("## Overall Score\n\n- `1.0`: fine\n- `0.0`: bad\n")
    with pytest.raises(UnsupportedRubric):
        parse_anchors("no section here")
