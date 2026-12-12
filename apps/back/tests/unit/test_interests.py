import pytest

from app.core.interests import decayed


def test_decayed_halves_per_half_life():
    assert decayed(4.0, 30, 30) == pytest.approx(2.0)
    assert decayed(4.0, 0, 30) == 4.0
    assert decayed(4.0, 60, 30) == pytest.approx(1.0)
