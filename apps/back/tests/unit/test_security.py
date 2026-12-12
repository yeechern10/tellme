"""Password hashing, session tokens, the username/password policy and the failed-attempt limiter."""

import pytest

from app.core import security
from app.core.security import AttemptLimiter


def test_hash_round_trip_and_wrong_password():
    stored = security.hash_password("correct horse")
    assert stored.startswith("scrypt$16384$8$1$")
    assert security.verify_password("correct horse", stored)
    assert not security.verify_password("correct horsE", stored)
    assert not security.needs_rehash(stored)


def test_same_password_gets_different_salts():
    assert security.hash_password("same password") != security.hash_password("same password")


def test_non_ascii_password():
    stored = security.hash_password("pässwörd-密码")
    assert security.verify_password("pässwörd-密码", stored)


@pytest.mark.parametrize("stored", [
    None, "", "plain", "bcrypt$1$2$3$x$y", "scrypt$16384$8$1$!!$abc", "scrypt$abc$8$1$AAAA$AAAA",
    "scrypt$1000$8$1$AAAA$AAAA",  # n not a power of two
    "scrypt$1073741824$8$1$AAAA$AAAA",  # n above policy: never computed
    "scrypt$16384$8$1$AAAA",  # missing part
])
def test_malformed_hashes_are_false_not_errors(stored):
    assert security.verify_password("anything", stored) is False


def test_weaker_parameters_need_rehash():
    weak = security.hash_password("x" * 8).replace("scrypt$16384$", "scrypt$1024$")
    assert security.needs_rehash(weak)
    assert security.needs_rehash("garbage")


def test_token_hash_is_stable_and_32_bytes():
    token = security.new_session_token()
    assert len(token) >= 40 and token != security.new_session_token()
    assert security.token_hash(token) == security.token_hash(token)
    assert len(security.token_hash(token)) == 32


@pytest.mark.parametrize("raw, normalized, ok", [
    ("  Ana.B  ", "ana.b", True),
    ("ANA_1", "ana_1", True),
    ("ab", "ab", False),  # too short
    ("a" * 33, "a" * 33, False),
    ("-ana", "-ana", False),  # must start with a letter or digit
    ("ana b", "ana b", False),
    ("admin", "admin", False),  # reserved
    ("Root", "root", False),
])
def test_username_policy(raw, normalized, ok):
    assert security.normalize_username(raw) == normalized
    assert (security.username_problem(normalized) is None) is ok


def test_password_policy():
    assert security.password_problem("1234567") is not None
    assert security.password_problem("12345678") is None
    assert security.password_problem("x" * 128) is None
    assert security.password_problem("x" * 129) is not None
    assert security.password_problem("密" * 128) is None  # 384 bytes: inside the byte ceiling
    assert security.password_problem("\ud800" * 8) is not None  # lone surrogate: not encodable as UTF-8


def test_limiter_blocks_after_max_failures_and_resets(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(security.time, "monotonic", lambda: now[0])
    limiter = AttemptLimiter(max_failures=3, window_seconds=60)
    for _ in range(3):
        assert limiter.retry_after("k") == 0
        limiter.fail("k")
    assert limiter.retry_after("k") > 0
    assert limiter.retry_after("other") == 0
    now[0] += 61  # the window slides past every failure
    assert limiter.retry_after("k") == 0
    limiter.fail("k")
    limiter.reset("k")
    assert limiter.retry_after("k") == 0


def test_limiter_is_bounded():
    limiter = AttemptLimiter(max_failures=1, window_seconds=60, max_keys=2)
    for key in ("a", "b", "c"):
        limiter.fail(key)
    assert limiter.retry_after("a") == 0  # evicted, least recently used
    assert limiter.retry_after("c") > 0


def test_normalize_email():
    assert security.normalize_email("  A@B.co ") == "a@b.co"
    assert security.normalize_email("") is None
    assert security.normalize_email(None) is None
    for bad in ("not-an-email", "a@b", "a b@c.de", "x" * 250 + "@b.co"):
        with pytest.raises(ValueError):
            security.normalize_email(bad)
