import pytest

from app.llm.evaluation.llm_judger import parse_single_score


@pytest.mark.parametrize(
    ("text", "expected"),
    [("0.75", 0.75), ("Score: 1", 1.0), ("0", 0.0), (" .5\n", 0.5), ("1e-1", 0.1)],
)
def test_parses_one_score_in_range(text, expected):
    assert parse_single_score(text) == pytest.approx(expected)


@pytest.mark.parametrize("text", ["", "no score", "0.5 or 0.6", "1.5", "-0.1", "0..5", "nan"])
def test_rejects_invalid_output(text):
    with pytest.raises(ValueError):
        parse_single_score(text)


def test_rejects_non_text():
    with pytest.raises(ValueError):
        parse_single_score(0.5)
