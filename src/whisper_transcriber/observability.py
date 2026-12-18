"""Simple observability (T3.3): one ``key=value`` line per session, no user content.

Dictated text, questions, answers, and clipboard never appear here: only counts,
durations, and backend names. Values with spaces or ``=`` are normalized.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable

_SAFE = re.compile(r"[^0-9A-Za-z_.:+/\\-]+")


def nearest_rank(values: Iterable[float], q: float) -> int:
    """Nearest-rank percentile (integer); 0 for an empty sequence."""
    ordered = sorted(values)
    if not ordered:
        return 0
    rank = max(1, math.ceil(q / 100 * len(ordered)))
    return round(ordered[rank - 1])


def _value(raw: object) -> str:
    if isinstance(raw, bool):
        return "true" if raw else "false"
    if isinstance(raw, float):
        return f"{raw:.2f}".rstrip("0").rstrip(".") or "0"
    text = _SAFE.sub("_", str(raw)).strip("_")
    return text or "-"


def format_event(event: str, **fields: object) -> str:
    """``event=session_end os=windows mode=dictate ...`` (fields in given order)."""
    parts = [f"event={_value(event)}"]
    parts += [f"{key}={_value(value)}" for key, value in fields.items()]
    return " ".join(parts)
