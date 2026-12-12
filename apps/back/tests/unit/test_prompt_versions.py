"""Prompt versioning: hard constraint "existing prompt version files are never edited"."""

import hashlib
import json
from pathlib import Path

import pytest

from app.core.config import Settings, _version_key
from app.core.paths import PROMPTS_DIR
from app.llm.prompts import get_prompt

HASHES = json.loads((Path(__file__).parent / "prompt_hashes.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("rel_path", sorted(HASHES))
def test_existing_prompt_version_files_are_unchanged(rel_path):
    path = PROMPTS_DIR / rel_path
    assert path.is_file(), f"prompt version {rel_path} was deleted or renamed"
    digest = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    assert digest == HASHES[rel_path], (
        f"{rel_path} was edited. Add a new vX.Y.Z.txt and a CHANGELOG entry instead."
    )


def test_every_prompt_file_is_recorded():
    # A new version file must be added to prompt_hashes.json so it is protected from later edits.
    on_disk = {p.relative_to(PROMPTS_DIR).as_posix() for p in PROMPTS_DIR.rglob("*.txt")}
    assert on_disk - set(HASHES) == set()


@pytest.mark.parametrize(
    ("stem", "expected"),
    [
        ("v1.0.0", (1, 1, 0, 0)),
        ("v2", (1, 2, 0, 0)),
        ("1.10.3", (1, 1, 10, 3)),
        ("deprecated 2.0.0", (0, 0, 0, 0)),
    ],
)
def test_version_key(stem, expected):
    assert _version_key(stem) == expected


def _write(dir_: Path, *names: str) -> Path:
    dir_.mkdir(parents=True, exist_ok=True)
    for name in names:
        (dir_ / name).write_text(name, encoding="utf-8")
    return dir_


def test_latest_picks_highest_semver_and_deprecated_sorts_lowest(tmp_path):
    d = _write(tmp_path / "p", "v1.2.0.txt", "v1.10.0.txt", "deprecated 9.0.0.txt")
    assert Settings.parse_prompt_version("latest", d) == "v1.10.0"


def test_explicit_version_must_exist(tmp_path):
    d = _write(tmp_path / "p", "v1.0.0.txt")
    assert Settings.parse_prompt_version("v1.0.0", d) == "v1.0.0"
    with pytest.raises(FileNotFoundError):
        Settings.parse_prompt_version("v9.9.9", d)


def test_latest_with_no_files_fails(tmp_path):
    d = tmp_path / "empty"
    d.mkdir()
    with pytest.raises(FileNotFoundError):
        Settings.parse_prompt_version("latest", d)


def test_get_prompt_latest_matches_settings_resolution():
    for name in ("event_resolution_agent", "event_summary_agent", "event_summary_judger"):
        latest = Settings.parse_prompt_version("latest", PROMPTS_DIR / name)
        assert get_prompt(name) == get_prompt(name, version=latest)
