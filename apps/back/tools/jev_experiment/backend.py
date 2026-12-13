"""Jev backends: the local jev-style package (optional dependency group `jev`), or a deterministic fake for tests."""

from typing import Any, Protocol

DEFAULT_RELEASE = "0.8b-v3"
CONTEXT_TOKENS = 25_600   # 0.8B v3: whole input (state + question + options)
HEAD_TOKENS = 2_048       # question + options budget, inside CONTEXT_TOKENS


class JevBackend(Protocol):
    name: str
    context_tokens: int
    head_tokens: int

    def decide(self, state: Any, questions: dict[str, dict]) -> dict:
        """The jev-style `decide` response: {"answers": {qid: {"probabilities": {...}, ...}}, "usage": {...}}."""
        ...


class JevStyleBackend:
    def __init__(self, release: str = DEFAULT_RELEASE, *, fake: bool = False, device: str | None = None):
        try:
            from jev_style import JevStyle
        except ImportError as e:  # the API image and CI don't install the `jev` group
            raise SystemExit("jev-style is not installed: run `uv sync --group jev` in apps/back") from e
        if fake:
            self._js = JevStyle(fake=True)
        elif device:
            self._js = JevStyle(backend="torch", release=release, device=device)
        else:
            self._js = JevStyle(backend="torch", release=release)
        self.name = "jev-style-fake" if fake else f"jev-style-{release}"
        self.context_tokens = CONTEXT_TOKENS
        self.head_tokens = HEAD_TOKENS

    def decide(self, state: Any, questions: dict[str, dict]) -> dict:
        return self._js.decide(state, questions)

    def close(self) -> None:
        self._js.close()


def score_question(instructions: str, levels: list[tuple[str, str]]) -> dict:
    """A Score question in the jev-style request format; levels are (label, description), lowest first."""
    return {"type": "score", "instructions": instructions,
            "criteria": [{"label": label, "description": description} for label, description in levels]}
