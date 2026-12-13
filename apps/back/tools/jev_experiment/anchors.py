"""Per-judger, per-prompt-version anchor text for the six score levels.

Each rubric's own "Overall Score" anchors describe the levels Jev chooses between. Only versions listed in
INCLUDED are used; their anchors are read from the frozen prompt file and must define exactly the six levels in
`metrics.LEVELS` (checked by tests/unit/test_jev_anchors.py). One rubric's anchors are never used for another.
"""

import re

from app.llm.prompts import get_prompt

from .metrics import LEVELS

# Audited 2026-12-13: every version below has an "## Overall Score" section with anchors 1.0, 0.8, ..., 0.0.
# event_keyword_matching_judger v3.0.0 also has a per-keyword relevance scale (0.0 unrelated ... 1.0); it is outside
# that section and not used. event_summary_judger v3.1.0 also has importance ranges; likewise not used.
INCLUDED: dict[str, tuple[str, ...]] = {
    "article_event_grouping_judger": ("v3.0.0",),
    "event_resolution_judger": ("v3.0.0",),
    "event_summary_judger": ("v3.0.0", "v3.1.0"),
    "event_keyword_matching_judger": ("v3.0.0",),
    "uncertain_resolution_judger": ("v1.0.0",),
}
# Older judger versions (v1.0.0, v2.0.0) are excluded: no scores in Langfuse use them, and they are not audited.

_SECTION_RE = re.compile(r"^## Overall Score\s*$(.*?)(?=^## |\Z)", re.MULTILINE | re.DOTALL)
_ANCHOR_RE = re.compile(r"^- `([01]\.\d)`:\s*(.+?)\s*$", re.MULTILINE)


class UnsupportedRubric(ValueError):
    pass


def parse_anchors(rubric: str) -> dict[float, str]:
    section = _SECTION_RE.search(rubric)
    if not section:
        raise UnsupportedRubric("no '## Overall Score' section")
    anchors = {float(level): text for level, text in _ANCHOR_RE.findall(section.group(1))}
    if sorted(anchors) != sorted(LEVELS):
        raise UnsupportedRubric(f"anchors {sorted(anchors)} are not the levels {list(LEVELS)}")
    return anchors


def is_included(judger_name: str, version: str) -> bool:
    return version in INCLUDED.get(judger_name, ())


def anchors_for(judger_name: str, version: str) -> dict[float, str]:
    if not is_included(judger_name, version):
        raise UnsupportedRubric(f"{judger_name} {version} is not an audited judger version")
    return parse_anchors(get_prompt(judger_name, version=version))
