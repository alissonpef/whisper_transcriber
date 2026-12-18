"""Canonical hotkey format (RF-34) and converters for gsettings, pynput, and Win32.

Canonical: lowercase modifiers and key joined by ``+`` (``ctrl+shift+space``).
Also reads legacy formats ``<Control><Shift>space`` (GNOME) and ``<ctrl>+<shift>+space``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

MODIFIER_ORDER = ("ctrl", "shift", "alt", "cmd")
_MODIFIER_ALIASES = {
    "ctrl": "ctrl",
    "control": "ctrl",
    "primary": "ctrl",
    "ctl": "ctrl",
    "shift": "shift",
    "alt": "alt",
    "option": "alt",
    "opt": "alt",
    "mod1": "alt",
    "cmd": "cmd",
    "command": "cmd",
    "super": "cmd",
    "meta": "cmd",
}

_NAMED_KEYS: dict[str, tuple[str, str, int]] = {
    # Canonical representations: gsettings, pynput, and Win32 virtual key.
    "space": ("space", "<space>", 0x20),
    "enter": ("Return", "<enter>", 0x0D),
    "tab": ("Tab", "<tab>", 0x09),
    "esc": ("Escape", "<esc>", 0x1B),
    "backspace": ("BackSpace", "<backspace>", 0x08),
    "insert": ("Insert", "<insert>", 0x2D),
    "delete": ("Delete", "<delete>", 0x2E),
    "home": ("Home", "<home>", 0x24),
    "end": ("End", "<end>", 0x23),
    "pageup": ("Page_Up", "<page_up>", 0x21),
    "pagedown": ("Page_Down", "<page_down>", 0x22),
    "left": ("Left", "<left>", 0x25),
    "up": ("Up", "<up>", 0x26),
    "right": ("Right", "<right>", 0x27),
    "down": ("Down", "<down>", 0x28),
}
_KEY_ALIASES = {
    "return": "enter",
    "escape": "esc",
    "spc": "space",
    "del": "delete",
    "ins": "insert",
    "page_up": "pageup",
    "page_down": "pagedown",
    "prior": "pageup",
    "next": "pagedown",
}

MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008
MOD_NOREPEAT = 0x4000
_WIN_MODS = {"ctrl": MOD_CONTROL, "shift": MOD_SHIFT, "alt": MOD_ALT, "cmd": MOD_WIN}
_GSETTINGS_MODS = {"ctrl": "<Control>", "shift": "<Shift>", "alt": "<Alt>", "cmd": "<Super>"}


class HotkeyError(ValueError):
    """Invalid hotkey."""


@dataclass(frozen=True, slots=True)
class HotkeySpec:
    modifiers: frozenset[str]
    key: str

    @property
    def canonical(self) -> str:
        mods = [m for m in MODIFIER_ORDER if m in self.modifiers]
        return "+".join([*mods, self.key])


def _normalize_key(raw: str) -> str:
    key = raw.strip().lower()
    key = _KEY_ALIASES.get(key, key)
    if (
        key in _NAMED_KEYS
        or re.fullmatch(r"[a-z0-9]", key)
        or re.fullmatch(r"f([1-9]|1\d|2[0-4])", key)
    ):
        return key
    raise HotkeyError(f"unknown key {raw.strip()!r}")


def _tokens(text: str) -> list[str]:
    stripped = text.strip()
    if stripped.startswith("<") and "+" not in stripped:
        # GNOME: <Control><Shift>space
        mods = re.findall(r"<([^>]+)>", stripped)
        key = re.sub(r"<[^>]+>", "", stripped)
        return [*mods, key] if key else mods
    return [t.strip().strip("<>") for t in stripped.split("+")]


def parse_hotkey(text: str, *, os_name: str = "linux") -> HotkeySpec:
    """Parse a canonical or legacy hotkey. ``cmd`` is only accepted on macOS."""
    if not text or not text.strip():
        raise HotkeyError("empty hotkey")
    parts = [p for p in _tokens(text) if p]
    if not parts:
        raise HotkeyError(f"invalid hotkey {text!r}")
    *mod_parts, key_part = parts
    modifiers: set[str] = set()
    for raw in mod_parts:
        mod = _MODIFIER_ALIASES.get(raw.lower())
        if mod is None:
            raise HotkeyError(f"unknown modifier {raw!r}")
        modifiers.add(mod)
    if _MODIFIER_ALIASES.get(key_part.lower()):
        raise HotkeyError(f"hotkey {text!r} missing final key")
    if "cmd" in modifiers and os_name != "macos":
        raise HotkeyError("'cmd' is only supported on macOS")
    if not modifiers:
        raise HotkeyError(f"hotkey {text!r} requires at least one modifier")
    return HotkeySpec(frozenset(modifiers), _normalize_key(key_part))


def _ordered(spec: HotkeySpec) -> list[str]:
    return [m for m in MODIFIER_ORDER if m in spec.modifiers]


def to_gsettings(spec: HotkeySpec) -> str:
    """``<Control><Shift>space`` (gsettings / GNOME)."""
    key = spec.key
    if key in _NAMED_KEYS:
        key = _NAMED_KEYS[key][0]
    elif key.startswith("f") and len(key) > 1:
        key = key.upper()
    return "".join(_GSETTINGS_MODS[m] for m in _ordered(spec)) + key


def to_pynput(spec: HotkeySpec) -> str:
    """``<ctrl>+<shift>+<space>`` (``pynput.keyboard.GlobalHotKeys``)."""
    if spec.key in _NAMED_KEYS:
        key = _NAMED_KEYS[spec.key][1]
    elif spec.key.startswith("f") and len(spec.key) > 1:
        key = f"<{spec.key}>"
    else:
        key = spec.key
    return "+".join([*(f"<{m}>" for m in _ordered(spec)), key])


def to_win32(spec: HotkeySpec) -> tuple[int, int]:
    """``(modifiers | MOD_NOREPEAT, VK)`` for ``RegisterHotKey``."""
    mods = MOD_NOREPEAT
    for mod in spec.modifiers:
        mods |= _WIN_MODS[mod]
    if spec.key in _NAMED_KEYS:
        vk = _NAMED_KEYS[spec.key][2]
    elif spec.key.startswith("f") and len(spec.key) > 1:
        vk = 0x70 + int(spec.key[1:]) - 1
    else:
        vk = ord(spec.key.upper())
    return mods, vk
