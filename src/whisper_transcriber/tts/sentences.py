"""Group LLM deltas into sentences for TTS (RF-20).

A sentence ends at ``.``, ``!``, ``?``, ``…``, or a newline, **followed by whitespace**.
Therefore, these do not split: decimal numbers (``3.5``, ``1,5``), versions (``v1.2.3``),
domains (``kubernetes.io``), and ``ex.:``. Common PT-BR abbreviations (``Sr.``, ``Dra.``,
``p.ex.``) and initials (``J. Silva``) also do not end a sentence, nor does a period
followed by a lowercase letter.

To decide, the splitter sometimes needs to see the next character: a ``.`` at the end of a
delta only becomes a boundary when the next delta starts with whitespace and an uppercase
letter (or when the text ends, in :meth:`SentenceSplitter.flush`).
"""

from __future__ import annotations

import re

TERMINATORS = ".!?…"
CLOSERS = "\"'”\N{RIGHT SINGLE QUOTATION MARK})»]"
DEFAULT_MAX_CHARS = 240  # Split long unpunctuated text at a comma or space.

# Lowercase without final period; "etc" can end a sentence.
ABBREVIATIONS = frozenset(
    {
        "sr",
        "sra",
        "srta",
        "srs",
        "sras",
        "dr",
        "dra",
        "drs",
        "dras",
        "prof",
        "profa",
        "profs",
        "eng",
        "arq",
        "adv",
        "av",
        "ex",
        "exs",
        "pág",
        "págs",
        "pp",
        "cap",
        "fig",
        "obs",
        "vol",
        "núm",
        "nº",
        "aprox",
        "máx",
        "mín",
        "tel",
        "cel",
        "ltda",
        "cia",
        "s.a",
        "p.ex",
        "i.e",
        "e.g",
        "vs",
        "sto",
        "sta",
        "jr",
        "séc",
        "depto",
        "art",
        "a.c",
        "d.c",
    }
)

SINGLE_LETTER_WORDS = frozenset("AEOÀÉ")  # PT-BR articles, conjunction, and verb.

_SOFT_BREAK = re.compile("[,;:—\N{EN DASH}]\\s")
_MD_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_MD_MARKS = re.compile(r"(\*\*|__|`+|~~)")
_MD_PREFIX = re.compile(r"^\s*(?:#{1,6}\s+|[-*•+]\s+|\d+[.)]\s+|>\s*)")
_SPACES = re.compile(r"\s+")


def _word_before(text: str, index: int) -> str:
    start = index
    while start > 0 and (text[start - 1].isalnum() or text[start - 1] in ".ºª"):
        start -= 1
    return text[start:index]


def _is_abbreviation(text: str, dot: int) -> bool:
    word = _word_before(text, dot)
    if not word:
        return False
    start = dot - len(word)
    if len(word) == 1 and word.isupper() and word not in SINGLE_LETTER_WORDS:
        # Initials must start a word; flags such as "-A." do not qualify.
        return start == 0 or text[start - 1].isspace()
    return word.lower() in ABBREVIATIONS


def _after_ending(text: str, start: int) -> int:
    """Skip adjacent punctuation and closing quotes after a terminator."""
    end = start + 1
    while end < len(text) and (text[end] in TERMINATORS or text[end] in CLOSERS):
        end += 1
    return end


def find_boundary(text: str, *, final: bool) -> int | None:
    """Index immediately after the 1st complete sentence in ``text``; ``None`` if none yet."""
    i = 0
    n = len(text)
    while i < n:
        char = text[i]
        if char == "\n":
            if text[:i].strip():
                return i + 1
            i += 1
            continue
        if char not in TERMINATORS:
            i += 1
            continue
        j = _after_ending(text, i)
        if j == n:
            return j if final else None  # Wait for the next character.
        if not text[j].isspace():
            i = j  # "3.5", "kubernetes.io", "ex.:"
            continue
        k = j
        while k < n and text[k].isspace():
            k += 1
        if k == n and not final:
            return None
        is_single_dot = char == "." and j == i + 1
        if is_single_dot and (_is_abbreviation(text, i) or (k < n and text[k].islower())):
            i = j
            continue
        return j
    return None


def clean_for_speech(sentence: str) -> str:
    """Strip markdown markup that the LLM sometimes outputs; does not change words."""
    text = _MD_LINK.sub(r"\1", sentence)
    text = _MD_PREFIX.sub("", text)
    text = _MD_MARKS.sub("", text)
    text = _SPACES.sub(" ", text).strip()
    return text if any(c.isalnum() for c in text) else ""


class SentenceSplitter:
    """Receives deltas (``feed``) and returns complete sentences, in order."""

    def __init__(self, max_chars: int = DEFAULT_MAX_CHARS) -> None:
        self.max_chars = max_chars
        self._buffer = ""

    @property
    def pending(self) -> str:
        return self._buffer

    def feed(self, delta: str) -> list[str]:
        self._buffer += delta
        return self._drain(final=False)

    def flush(self) -> list[str]:
        sentences = self._drain(final=True)
        rest = self._buffer.strip()
        self._buffer = ""
        if rest:
            sentences.append(rest)
        return sentences

    def _drain(self, *, final: bool) -> list[str]:
        out: list[str] = []
        while True:
            cut = find_boundary(self._buffer, final=final)
            if cut is None:
                break
            sentence = self._buffer[:cut].strip()
            self._buffer = self._buffer[cut:]
            if sentence:
                out.append(sentence)
        while len(self._buffer) > self.max_chars:
            cut = self._soft_cut(self._buffer)
            out.append(self._buffer[:cut].strip())
            self._buffer = self._buffer[cut:].lstrip()
        return out

    def _soft_cut(self, text: str) -> int:
        window = text[: self.max_chars]
        breaks = [m.end() for m in _SOFT_BREAK.finditer(window) if m.end() >= self.max_chars // 4]
        if breaks:
            return breaks[-1]
        space = window.rfind(" ")
        return space + 1 if space > 0 else self.max_chars


def split_sentences(text: str) -> list[str]:
    splitter = SentenceSplitter()
    return splitter.feed(text) + splitter.flush()
