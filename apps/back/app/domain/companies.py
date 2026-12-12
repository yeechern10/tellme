"""Company identity: one normalized form per name, so 'NVIDIA Corp.' and 'Nvidia' are the same company."""

import re
import unicodedata

# Legal-form words dropped from the end of a name ('Anthropic PBC' -> 'anthropic', 'Sdn Bhd' -> '').
LEGAL_SUFFIXES = frozenset({
    "inc", "incorporated", "corp", "corporation", "co", "company", "ltd", "limited", "llc", "plc", "ag", "sa",
    "gmbh", "holdings", "holding", "pbc", "nv", "se", "bhd", "berhad", "sdn", "pte", "kk", "lp", "llp",
})

_NON_WORD = re.compile(r"[^a-z0-9]+")


def normalize_company_name(name: str) -> str:
    """Lowercase, fold accents, drop dots and apostrophes, treat other punctuation as spaces and drop trailing
    legal suffixes.

    Returns '' for a name with no letters or digits. A name made only of suffix words ('Company') is kept as is."""
    folded = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii").lower()
    folded = folded.replace("&", " and ").replace(".", "").replace("'", "")  # 'S.A.' -> 'sa', "McDonald's"
    words = [w for w in _NON_WORD.split(folded) if w]
    while len(words) > 1 and words[-1] in LEGAL_SUFFIXES:
        words.pop()
    return " ".join(words)
