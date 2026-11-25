"""Mechanical verbatim check for extracted evidence sentences.

No AI. Normalises both sides identically, then compares by substring.
"""
from __future__ import annotations

import unicodedata

MIN_EVIDENCE_CHARS = 10

# Each replacement is intentional and narrow. Do NOT widen to strip other
# characters — the point is to tolerate typographic variation, not wording.
_REPLACEMENTS = {
    "\u2018": "'",   # left single quote
    "\u2019": "'",   # right single quote / apostrophe
    "\u201C": '"',   # left double quote
    "\u201D": '"',   # right double quote
    "\u2013": "-",   # en dash
    "\u2014": "-",   # em dash
    "\u00A0": " ",   # non-breaking space
}


def normalize_for_match(s: str) -> str:
    """Unicode NFC, straighten quotes/dashes, collapse whitespace, strip.

    Case-SENSITIVE. No other leniency.
    """
    if not s:
        return ""
    s = unicodedata.normalize("NFC", s)
    for old, new in _REPLACEMENTS.items():
        s = s.replace(old, new)
    s = " ".join(s.split())
    return s.strip()


def evidence_in_text(evidence: str, text: str) -> bool:
    """True only if evidence is a verbatim substring of text.

    False when: evidence is empty; evidence contains "..." or "…"; normalized
    evidence is shorter than MIN_EVIDENCE_CHARS; or the normalized evidence
    is not a substring of the normalized text.
    """
    if not evidence:
        return False
    if "..." in evidence or "\u2026" in evidence:
        return False
    ev = normalize_for_match(evidence)
    if len(ev) < MIN_EVIDENCE_CHARS:
        return False
    if not text:
        return False
    tx = normalize_for_match(text)
    return ev in tx