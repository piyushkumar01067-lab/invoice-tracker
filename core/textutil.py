"""Name / number normalisation shared by the generator, the rules and the features."""
from __future__ import annotations

import re

from rapidfuzz import fuzz

_SUFFIXES = {"inc", "llc", "co", "ltd", "corp", "corporation", "company", "limited"}


def normalize_name(name: str | None) -> str:
    """Lower-case, strip punctuation and legal suffixes so 'Hansen Resin Inc.' ~ 'hansen resin'."""
    if not name:
        return ""
    words = re.sub(r"[^a-z0-9& ]", " ", name.lower()).split()
    words = [w for w in words if w not in _SUFFIXES]
    return " ".join(words)


def name_similarity(a: str | None, b: str | None) -> float:
    """0-100 similarity of two vendor names (token-sort ratio on normalised names)."""
    return float(fuzz.token_sort_ratio(normalize_name(a), normalize_name(b)))


def normalize_invoice_number(n: str | None) -> str:
    """Upper-case alphanumerics only, so 'abc-25 01' == 'ABC2501'."""
    return re.sub(r"[^A-Z0-9]", "", (n or "").upper())


def normalize_po(n: str | None) -> str | None:
    """'po 00123' / 'PO-00123' -> 'PO-00123'. Returns None for empty input."""
    if not n:
        return None
    m = re.search(r"(\d{3,})", str(n))
    return f"PO-{m.group(1)}" if m else str(n).strip().upper()
