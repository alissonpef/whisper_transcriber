"""Edit values in ``config.toml`` while preserving comments and file order.

Used by the settings window: updates only the value of ``key = value`` inside a
``[section]`` (keeping any trailing comment), creates the key or section if missing, and
writes only if the result remains valid TOML. Writes are atomic (temp file + ``replace``).
Accepts bool, int, float, str, and flat sequences of those types.
"""

from __future__ import annotations

import json
import re
import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from whisper_transcriber.config import ConfigError

_HEADER = re.compile(r"^\s*\[\s*([^\[\]]+?)\s*\]\s*(#.*)?$")
Value = bool | int | float | str | Sequence[Any]


def format_value(value: Any) -> str:
    """Python value -> TOML literal."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int | float):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, Sequence):
        return "[" + ", ".join(format_value(item) for item in value) + "]"
    raise TypeError(f"type has no TOML representation: {type(value).__name__}")


def _split_value(rest: str) -> tuple[str, str]:
    """``rest`` is everything after ``=``: returns (raw value, comment with leading space)."""
    text = rest.strip()
    if text.startswith(('"', "'")):
        quote = text[0]
        i = 1
        while i < len(text):
            if text[i] == "\\" and quote == '"':
                i += 2
                continue
            if text[i] == quote:
                break
            i += 1
        value, tail = text[: i + 1], text[i + 1 :]
    elif text.startswith("["):
        end = text.find("]")
        if end == -1:
            raise ConfigError("multiline list: edit config.toml manually")
        value, tail = text[: end + 1], text[end + 1 :]
    else:
        hash_at = text.find("#")
        value, tail = (text, "") if hash_at == -1 else (text[:hash_at].rstrip(), text[hash_at:])
    comment = tail.strip()
    return value, (f"  {comment}" if comment else "")


def update_text(text: str, updates: Mapping[str, Mapping[str, Value]]) -> str:
    """Apply ``{section: {key: value}}`` to a TOML string."""
    lines = text.splitlines()
    for section, items in updates.items():
        for key, value in items.items():
            lines = _set_key(lines, section, key, format_value(value))
    out = "\n".join(lines)
    return out + "\n" if out and not out.endswith("\n") else out


def _set_key(lines: list[str], section: str, key: str, literal: str) -> list[str]:
    key_re = re.compile(rf"^(\s*){re.escape(key)}\s*=(.*)$")
    current = ""  # The root table precedes the first header.
    section_end = None  # Index after the final content line of the section.
    found_section = False
    for index, line in enumerate(lines):
        header = _HEADER.match(line)
        if header:
            if found_section:
                break
            current = header.group(1).strip()
            if current == section:
                found_section = True
                section_end = index + 1
            continue
        if current == section and line.strip():
            match = key_re.match(line)
            if match and not line.lstrip().startswith("#"):
                _, comment = _split_value(match.group(2))
                lines[index] = f"{match.group(1)}{key} = {literal}{comment}"
                return lines
            if not line.lstrip().startswith("#") or section_end is not None:
                section_end = index + 1
    if found_section and section_end is not None:
        lines.insert(section_end, f"{key} = {literal}")
        return lines
    if lines and lines[-1].strip():
        lines.append("")
    return [*lines, f"[{section}]", f"{key} = {literal}"]


def update_config_file(path: Path, updates: Mapping[str, Mapping[str, Value]]) -> Path:
    """Edit ``path`` (creating it empty if missing). Returns the written path."""
    original = path.read_text(encoding="utf-8") if path.exists() else ""
    new_text = update_text(original, updates)
    try:
        tomllib.loads(new_text)
    except tomllib.TOMLDecodeError as exc:  # Do not persist invalid TOML.
        raise ConfigError(f"edit would produce invalid TOML ({exc}); nothing was written") from exc
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        backup = path.with_suffix(path.suffix + ".bak")
        backup.write_text(original, encoding="utf-8")
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(new_text, encoding="utf-8")
    temp.replace(path)
    return path
