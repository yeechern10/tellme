"""Password hashing, session tokens, username policy and a login-attempt limiter.

Passwords: stdlib scrypt, stored as `scrypt$n$r$p$<salt b64>$<hash b64>`, so the parameters travel with the hash
and can be raised later (`needs_rehash`). Session tokens are random; only their sha256 is stored.
"""

import base64
import hashlib
import hmac
import re
import secrets
import threading
import time
from collections import OrderedDict, deque

SCRYPT_N, SCRYPT_R, SCRYPT_P = 2**14, 8, 1
SALT_BYTES = 16
HASH_BYTES = 32
_MAXMEM = 64 * 1024 * 1024

PASSWORD_MIN_CHARS = 8
PASSWORD_MAX_CHARS = 128
PASSWORD_MAX_BYTES = 512  # UTF-8; 128 characters never exceed it, the check guards against surprises

USERNAME_PATTERN = re.compile(r"[a-z0-9][a-z0-9._-]{2,31}")
RESERVED_USERNAMES = frozenset({
    "admin", "administrator", "root", "system", "sys", "superuser", "tellme", "api", "airflow", "support",
    "service", "staff", "owner", "me", "null", "none", "anonymous", "guest",
})


def normalize_username(raw: str) -> str:
    """Trimmed and lower-cased: usernames are case-insensitive."""
    return raw.strip().lower()


def username_problem(username: str) -> str | None:
    """Why a normalized username is not allowed, or None."""
    if not USERNAME_PATTERN.fullmatch(username):
        return ("username must be 3-32 characters: lowercase letters, digits, '.', '_' or '-', "
                "starting with a letter or digit")
    if username in RESERVED_USERNAMES:
        return f"username {username!r} is reserved"
    return None


def password_problem(password: str) -> str | None:
    """Why a password is not allowed, or None. Checked before hashing."""
    if not PASSWORD_MIN_CHARS <= len(password) <= PASSWORD_MAX_CHARS:
        return f"password must be {PASSWORD_MIN_CHARS}-{PASSWORD_MAX_CHARS} characters"
    try:
        encoded = password.encode("utf-8")
    except UnicodeEncodeError:
        return "password must be valid UTF-8 text"
    if len(encoded) > PASSWORD_MAX_BYTES:
        return f"password must be at most {PASSWORD_MAX_BYTES} bytes in UTF-8"
    return None


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _scrypt(password: str, salt: bytes, n: int, r: int, p: int, length: int) -> bytes:
    return hashlib.scrypt(password.encode("utf-8"), salt=salt, n=n, r=r, p=p, dklen=length, maxmem=_MAXMEM)


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(SALT_BYTES)
    digest = _scrypt(password, salt, SCRYPT_N, SCRYPT_R, SCRYPT_P, HASH_BYTES)
    return f"scrypt${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}${_b64(salt)}${_b64(digest)}"


def _parse(stored: str) -> tuple[int, int, int, bytes, bytes] | None:
    try:
        scheme, n, r, p, salt, digest = stored.split("$")
        if scheme != "scrypt":
            return None
        n, r, p = int(n), int(r), int(p)
        salt, digest = base64.b64decode(salt, validate=True), base64.b64decode(digest, validate=True)
    except (AttributeError, ValueError):
        return None
    # Refuse parameters that are invalid or would cost more than this policy allows.
    if n < 2 or n & (n - 1) or n > 2**20 or not 1 <= r <= 32 or not 1 <= p <= 16 or not salt or not digest:
        return None
    if 128 * r * n * p > _MAXMEM // 2 or len(digest) > 64:
        return None
    return n, r, p, salt, digest


def verify_password(password: str, stored: str | None) -> bool:
    """True if `password` matches. Malformed, unsupported or missing hashes are False, never an error."""
    parsed = _parse(stored) if stored else None
    if parsed is None:
        return False
    n, r, p, salt, digest = parsed
    try:
        candidate = _scrypt(password, salt, n, r, p, len(digest))
    except (ValueError, UnicodeEncodeError, MemoryError):
        return False
    return hmac.compare_digest(candidate, digest)


def needs_rehash(stored: str) -> bool:
    parsed = _parse(stored)
    return parsed is None or (parsed[0], parsed[1], parsed[2]) < (SCRYPT_N, SCRYPT_R, SCRYPT_P)


# Verified against when the user does not exist, so an unknown name costs the same time as a wrong password.
DUMMY_HASH = hash_password(secrets.token_urlsafe(16))


def new_session_token() -> str:
    return secrets.token_urlsafe(32)


def token_hash(token: str) -> bytes:
    """32-byte sha256: the only form of a token the database holds."""
    return hashlib.sha256(token.encode("utf-8")).digest()


class AttemptLimiter:
    """Failed attempts per key in a sliding window, in memory (the API runs one process).

    Bounded: at most `max_keys` keys are tracked; the least recently used is dropped first."""

    def __init__(self, max_failures: int, window_seconds: float, max_keys: int = 10_000):
        self.max_failures = max_failures
        self.window = window_seconds
        self.max_keys = max_keys
        self._failures: OrderedDict[str, deque[float]] = OrderedDict()
        self._lock = threading.Lock()

    def _prune(self, key: str, now: float) -> deque[float] | None:
        failures = self._failures.get(key)
        if failures is None:
            return None
        while failures and failures[0] <= now - self.window:
            failures.popleft()
        if not failures:
            del self._failures[key]
            return None
        return failures

    def retry_after(self, key: str) -> int:
        """Seconds until another attempt is allowed; 0 when allowed now."""
        now = time.monotonic()
        with self._lock:
            failures = self._prune(key, now)
            if failures is None or len(failures) < self.max_failures:
                return 0
            return max(1, int(failures[0] + self.window - now) + 1)

    def fail(self, key: str) -> None:
        now = time.monotonic()
        with self._lock:
            failures = self._prune(key, now)
            if failures is None:
                failures = self._failures[key] = deque()
            self._failures.move_to_end(key)
            failures.append(now)
            if len(failures) > self.max_failures:
                failures.popleft()
            while len(self._failures) > self.max_keys:
                self._failures.popitem(last=False)

    def reset(self, key: str) -> None:
        with self._lock:
            self._failures.pop(key, None)


EMAIL_MAX_CHARS = 254
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def normalize_email(value: str | None) -> str | None:
    """Trimmed, lower-cased email, or None for blank. Raises ValueError for a malformed address."""
    if value is None:
        return None
    email = value.strip().lower()
    if not email:
        return None
    if len(email) > EMAIL_MAX_CHARS or not _EMAIL_RE.match(email):
        raise ValueError("invalid email address")
    return email
