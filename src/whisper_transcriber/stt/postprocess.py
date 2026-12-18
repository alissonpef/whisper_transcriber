"""STT text post-processing (T1.7, RF-08).

A segment is discarded if:

(a) the endpointer saw no speech in the chunk (``has_speech=False``);
(b) the model marked ``no_speech`` across all subsegments (``Transcript.no_speech``);
(c) the text is only a known hallucination (``stt.hallucination_blocklist``);
(d) the text is prompt echo: equal to ``initial_prompt`` or ``hotwords``, or a ≥ 3-word
    span from the style prompt or ``hotwords``. A single word matching a glossary term is
    **not** echo (the user may dictate just "pytest"), and repeating 3 words from the context
    tail is not echo either (the user may repeat a phrase) (D-012).

Afterward: glossary aliases, spacing cleanup, and joining with previous session text.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from whisper_transcriber.stt.base import SttRequest, Transcript
from whisper_transcriber.stt.glossary import Glossary, fold

ECHO_MIN_WORDS = 3
_WORDS = re.compile(r"\w+")
_SENTENCE_END = (".", "!", "?", "…", ":")


@dataclass(frozen=True, slots=True)
class PostResult:
    text: str  # Empty when discarded.
    dropped: str | None = (
        None  # motivo: no_vad_speech | no_speech | blocklist | prompt_echo | empty
    )


def normalize_words(text: str) -> list[str]:
    """Lowercase, accent-free, punctuation-free words (for comparison)."""
    return _WORDS.findall(fold(text))


def is_blocklisted(text: str, blocklist: Sequence[str]) -> bool:
    words = " ".join(normalize_words(text))
    if not words:
        return False
    rest = f" {words} "
    for phrase in blocklist:
        needle = " ".join(normalize_words(phrase))
        if needle:
            rest = rest.replace(f" {needle} ", " ")
    return not rest.strip()


def is_prompt_echo(
    text: str,
    *,
    equals: Sequence[str | None] = (),
    contained_in: Sequence[str | None] = (),
) -> bool:
    """Echo: text equal to any of ``equals`` or a span (≥ 3 words) of ``contained_in``."""
    words = normalize_words(text)
    if not words:
        return False
    joined = " ".join(words)
    for prompt in (*equals, *contained_in):
        if prompt and joined == " ".join(normalize_words(prompt)):
            return True
    if len(words) < ECHO_MIN_WORDS:
        return False
    for prompt in contained_in:
        reference = " ".join(normalize_words(prompt or ""))
        if reference and f" {joined} " in f" {reference} ":
            return True
    return False


def clean_spacing(text: str) -> str:
    text = " ".join(text.split())
    text = re.sub(r"\s+([,.;:!?…])", r"\1", text)
    return text.strip()


def join_text(previous: str, new: str, *, keep_case: Sequence[str] = ()) -> str:
    """Join new segment text to the previous session text.

    - After a sentence ending, ensure the new chunk starts with an uppercase letter.
    - Mid-sentence (cut without punctuation), Whisper often capitalizes the 1st word:
      it is lowercased if it is a common word (``Roda`` → ``roda``), while glossary terms
      and acronyms stay as-is.
    """
    new = clean_spacing(new)
    if not new:
        return previous
    previous = previous.rstrip()
    if not previous:
        return _capitalize(new)
    if previous.endswith(_SENTENCE_END):
        new = _capitalize(new)
    else:
        first, _, rest = new.partition(" ")
        protected = {fold(term) for term in keep_case}
        if (
            len(first) > 1
            and first[0].isupper()
            and first[1:].islower()
            and fold(first.rstrip(",.;:!?")) not in protected
        ):
            new = first[0].lower() + first[1:] + (f" {rest}" if rest else "")
    return f"{previous} {new}"


def _capitalize(text: str) -> str:
    return text[:1].upper() + text[1:] if text else text


class PostProcessor:
    def __init__(
        self,
        blocklist: Sequence[str] = (),
        glossary: Glossary | None = None,
        *,
        style_prompt: str = "",
    ) -> None:
        self.blocklist = list(blocklist)
        self.glossary = glossary or Glossary([])
        self.style_prompt = style_prompt

    def process(self, transcript: Transcript, req: SttRequest, *, has_speech: bool) -> PostResult:
        if not has_speech:
            return PostResult("", "no_vad_speech")
        if transcript.no_speech:
            return PostResult("", "no_speech")
        text = clean_spacing(transcript.raw_text)
        if not normalize_words(text):
            return PostResult("", "empty")
        if is_blocklisted(text, self.blocklist):
            return PostResult("", "blocklist")
        if is_prompt_echo(
            text,
            equals=(req.initial_prompt,),
            contained_in=(self.style_prompt, req.hotwords),
        ):
            return PostResult("", "prompt_echo")
        return PostResult(clean_spacing(self.glossary.apply_aliases(text)))
