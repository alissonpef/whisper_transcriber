"""PT-BR normalization for WER/CER and term accuracy (Section 6.1).

Lowercased, punctuation removed, and whitespace collapsed. Spelled-out numbers <-> digits
are **not** normalized (difference recorded in SUMMARY).
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence

_PUNCT = re.compile(r"[^\w\s]", flags=re.UNICODE)
_SPACES = re.compile(r"\s+")


def strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def normalize_text(text: str) -> str:
    """Text for WER/CER: lowercase, no punctuation (``_`` included), single spaces."""
    lowered = unicodedata.normalize("NFC", text).lower().replace("_", " ")
    return _SPACES.sub(" ", _PUNCT.sub(" ", lowered)).strip()


def normalize_for_terms(text: str) -> str:
    return strip_accents(normalize_text(text))


def term_hit(term: str, hypothesis: str) -> bool:
    """Term present with word boundary (case/accent-insensitive)."""
    needle = normalize_for_terms(term)
    if not needle:
        return False
    haystack = normalize_for_terms(hypothesis)
    return re.search(rf"(?<!\w){re.escape(needle)}(?!\w)", haystack) is not None


def term_accuracy(pairs: Sequence[tuple[Sequence[str], str]]) -> float:
    """``pairs`` = (expected terms, hypothesis). Hits / total terms."""
    total = sum(len(terms) for terms, _ in pairs)
    hits = sum(term_hit(t, hyp) for terms, hyp in pairs for t in terms)
    return hits / total if total else float("nan")


def tail_hit(last_term: str, hypothesis: str, window: int = 3) -> bool:
    """Last expected term is within the last ``window`` words of the hypothesis."""
    words = normalize_for_terms(hypothesis).split()
    tail = " ".join(words[-(window + len(last_term.split()) - 1) :])
    return term_hit(last_term, tail)
