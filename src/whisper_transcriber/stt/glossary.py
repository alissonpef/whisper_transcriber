"""Glossary ``hotwords.txt`` (RF-14, Section 5.8).

- Canonical terms → faster-whisper ``hotwords`` parameter, up to ``glossary_token_budget``
  tokens (counted with the model tokenizer).
- Variants → replaced with the canonical term **after** STT: case-insensitive,
  accent-insensitive, and word-boundary matched. Applies even to terms outside the budget.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from whisper_transcriber.logging_setup import get_logger

log = get_logger("stt.glossary")

MAX_LINES = 300
SEPARATOR = ", "


@dataclass(frozen=True, slots=True)
class GlossaryEntry:
    term: str
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class HotwordsBudget:
    hotwords: str | None  # None if no entries fit or the glossary is empty.
    included: tuple[str, ...]
    excluded: tuple[str, ...]
    tokens: int


@dataclass(slots=True)
class Glossary:
    entries: list[GlossaryEntry] = field(default_factory=list)
    source: Path | None = None
    _alias_pattern: re.Pattern[str] | None = None
    _alias_targets: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._compile()

    @property
    def terms(self) -> list[str]:
        return [entry.term for entry in self.entries]

    def budget(self, max_tokens: int, count_tokens: Callable[[str], int]) -> HotwordsBudget:
        return build_hotwords(self.entries, max_tokens, count_tokens)

    def apply_aliases(self, text: str) -> str:
        if self._alias_pattern is None or not text:
            return text
        folded = fold(text)
        out: list[str] = []
        last = 0
        for match in self._alias_pattern.finditer(folded):
            out.append(text[last : match.start()])
            out.append(self._alias_targets[_squash(match.group(0))])
            last = match.end()
        out.append(text[last:])
        return "".join(out)

    def _compile(self) -> None:
        targets: dict[str, str] = {}
        for entry in self.entries:
            for alias in entry.aliases:
                key = _squash(fold(alias))
                if key and key not in targets:  # 1ª definição vence (ordem = prioridade)
                    targets[key] = entry.term
        self._alias_targets = targets
        if not targets:
            self._alias_pattern = None
            return
        # mais longos primeiro: "postgres q l" antes de "postgres"
        alternatives = sorted(targets, key=len, reverse=True)
        body = "|".join(r"\s+".join(map(re.escape, alias.split(" "))) for alias in alternatives)
        self._alias_pattern = re.compile(rf"(?<!\w)(?:{body})(?!\w)")


def fold(text: str) -> str:
    """Lowercase without accents, **preserving the exact length** of the original."""
    if text.isascii():
        return text.lower()
    out: list[str] = []
    for ch in text:
        base = "".join(c for c in unicodedata.normalize("NFD", ch) if not unicodedata.combining(c))
        low = base.lower()
        out.append(low if len(low) == 1 else ch.lower()[:1] or ch)
    return "".join(out)


def _squash(text: str) -> str:
    return " ".join(text.split())


def parse_hotwords(
    text: str, *, source: str = "hotwords.txt", warnings: list[str] | None = None
) -> list[GlossaryEntry]:
    """Parse ``term => variant | variant`` format; ``warnings`` collects warning messages."""

    def warn(message: str) -> None:
        log.warning("%s", message)
        if warnings is not None:
            warnings.append(message)

    entries: list[GlossaryEntry] = []
    seen: set[str] = set()
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if len(entries) >= MAX_LINES:
            warn(f"{source}: more than {MAX_LINES} terms; remaining entries ignored")
            break
        term, _, variants = line.partition("=>")
        term = _squash(term)
        if not term:
            warn(f"{source}:{lineno}: line without canonical term ignored")
            continue
        if fold(term) in seen:
            warn(f"{source}:{lineno}: duplicate term ignored ({term})")
            continue
        seen.add(fold(term))
        aliases = tuple(_squash(v) for v in variants.split("|") if _squash(v))
        entries.append(GlossaryEntry(term, aliases))
    return entries


def load_glossary(path: Path | None, *, warnings: list[str] | None = None) -> Glossary:
    """Load glossary; missing file = empty glossary (not an error)."""
    if path is None or not path.is_file():
        return Glossary([], source=path)
    text = path.read_text(encoding="utf-8-sig")
    return Glossary(parse_hotwords(text, source=path.name, warnings=warnings), source=path)


class GlossaryWatcher:
    """RF-15: reload the glossary when the file changes (checked at the start of each session).

    Changes are detected by ``(st_mtime_ns, st_size)``; a missing file counts as a change
    (becomes an empty glossary). An unreadable file keeps the previous glossary.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self.glossary = Glossary([], source=path)
        self._stamp: tuple[int, int] | None = None
        self._loaded = False

    def _current_stamp(self) -> tuple[int, int] | None:
        try:
            st = self.path.stat()
        except OSError:
            return None
        return (st.st_mtime_ns, st.st_size)

    def refresh(self) -> bool:
        """Reload if changed; return ``True`` when the glossary was replaced."""
        stamp = self._current_stamp()
        if self._loaded and stamp == self._stamp:
            return False
        try:
            glossary = load_glossary(self.path)
        except (OSError, UnicodeDecodeError) as exc:
            log.warning("glossary not reloaded (%s); keeping previous", type(exc).__name__)
            return False
        changed = self._loaded
        self.glossary = glossary
        self._stamp = stamp
        self._loaded = True
        if changed:
            log.info("glossary reloaded: %d terms", len(glossary.entries))
        return True


def build_hotwords(
    entries: Sequence[GlossaryEntry] | Iterable[GlossaryEntry],
    max_tokens: int,
    count_tokens: Callable[[str], int],
) -> HotwordsBudget:
    """Terms in file order up to the token budget (excess terms are excluded)."""
    included: list[str] = []
    excluded: list[str] = []
    tokens = 0
    for entry in entries:
        if excluded or max_tokens <= 0:
            excluded.append(entry.term)
            continue
        candidate = SEPARATOR.join([*included, entry.term])
        cost = count_tokens(candidate)
        if cost <= max_tokens:
            included.append(entry.term)
            tokens = cost
        else:
            excluded.append(entry.term)
    if excluded:
        log.info("glossary: %d terms outside the %d-token budget", len(excluded), max_tokens)
    hotwords = SEPARATOR.join(included) if included else None
    return HotwordsBudget(hotwords, tuple(included), tuple(excluded), tokens)


def approximate_tokens(text: str) -> int:
    """Estimate (~3 chars per BPE token) when the model tokenizer is not cached."""
    return max(1, -(-len(text) // 3))


def check_glossary(
    path: Path, budget: int, count_tokens: Callable[[str], int], *, exact: bool = True
) -> dict[str, object]:
    """Report for ``wt glossary check`` (Section 5.8/5.10): terms, aliases, budget."""
    warnings: list[str] = []
    glossary = load_glossary(path, warnings=warnings)
    result = glossary.budget(budget, count_tokens)
    if result.excluded:
        warnings.append(
            f"{len(result.excluded)} term(s) outside the {budget}-token budget "
            f"(excluded from hotwords; aliases still apply): {', '.join(result.excluded)}"
        )
    return {
        "path": str(path),
        "exists": path.is_file(),
        "terms": len(glossary.entries),
        "aliases": sum(len(e.aliases) for e in glossary.entries),
        "budget": budget,
        "tokens": result.tokens,
        "token_count": "exact" if exact else "approximate",
        "included": list(result.included),
        "excluded": list(result.excluded),
        "hotwords": result.hotwords,
        "warnings": warnings,
    }
