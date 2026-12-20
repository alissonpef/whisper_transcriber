"""[M] Cmd+V with ``CGEvent`` (rule 5.6-9), with ``osascript`` fallback.

``CGEventCreateKeyboardEvent(None, 9, down)`` + ``CGEventSetFlags(Command)`` +
``CGEventPost(kCGHIDEventTap)``. Keycode 9 is the physical "V" position on ANSI
layouts; on non-QWERTY layouts (Dvorak) the shortcut may differ, in which case the
``osascript`` fallback helps (``keystroke "v"`` uses the character). Without
Accessibility the event is silently dropped, so :meth:`CGEventPaste.precheck` returns
``accessibility_denied`` and the text stays in the clipboard with a notification (RF-37).
"""

from __future__ import annotations

import importlib
import subprocess
import sys
from collections.abc import Callable
from typing import Any

from whisper_transcriber.desktop.base import PasteError
from whisper_transcriber.desktop.hotkey_spec import MODIFIER_ORDER, parse_hotkey
from whisper_transcriber.desktop.linux._run import Runner, default_runner
from whisper_transcriber.logging_setup import get_logger, redacted_exception

log = get_logger("desktop.macos.paste")

KEYCODE_V = 9
OSASCRIPT_MODIFIERS = {
    "cmd": "command down",
    "ctrl": "control down",
    "shift": "shift down",
    "alt": "option down",
}


def _import_quartz() -> Any:
    importlib.import_module("Quartz")
    Quartz = sys.modules["Quartz"]

    return Quartz


class CGEventPaste:
    name = "cgevent"

    def __init__(
        self,
        *,
        quartz: Any | None = None,
        trusted: Callable[[], bool | None] | None = None,
    ) -> None:
        self._quartz = quartz
        self._trusted = trusted

    def _q(self) -> Any:
        if self._quartz is None:
            self._quartz = _import_quartz()
        return self._quartz

    def available(self) -> bool:
        try:
            self._q()
        except Exception as exc:  # Keep CGEvent capability probe failures inside this boundary.
            log.debug(
                "Cgevent capability probe failed (%s)",
                type(exc).__name__,
                exc_info=redacted_exception(exc),
            )
            return False
        return True

    def precheck(self) -> str | None:
        if self._trusted is None:
            return None
        try:
            return "accessibility_denied" if self._trusted() is False else None
        except Exception:
            log.debug("Accessibility check failed", exc_info=True)
            return None

    def _flags(self, quartz: Any, mods: frozenset[str]) -> int:
        masks = {
            "cmd": quartz.kCGEventFlagMaskCommand,
            "ctrl": quartz.kCGEventFlagMaskControl,
            "shift": quartz.kCGEventFlagMaskShift,
            "alt": quartz.kCGEventFlagMaskAlternate,
        }
        flags = 0
        for mod in mods:
            flags |= masks[mod]
        return flags

    def send(self, combo: str) -> None:
        spec = parse_hotkey(combo, os_name="macos")
        if spec.key != "v":
            raise PasteError("unsupported_combo", f"CGEvent only sends V (got {combo})")
        quartz = self._q()
        flags = self._flags(quartz, frozenset(spec.modifiers))
        try:
            for down in (True, False):
                event = self._keyboard_event(quartz, down)
                quartz.CGEventSetFlags(event, flags)
                quartz.CGEventPost(quartz.kCGHIDEventTap, event)
        except PasteError:
            raise
        except Exception as exc:
            raise PasteError("cgevent_failed", str(exc)) from exc

    @staticmethod
    def _keyboard_event(quartz: Any, down: bool) -> Any:
        event = quartz.CGEventCreateKeyboardEvent(None, KEYCODE_V, down)
        if event is None:
            raise PasteError("cgevent_failed", "CGEventCreateKeyboardEvent returned null")
        return event


class OsascriptPaste:
    name = "osascript"

    def __init__(self, *, runner: Runner | None = None) -> None:
        self._run = runner or default_runner

    def available(self) -> bool:
        return True  # osascript is built into macOS.

    def send(self, combo: str) -> None:
        spec = parse_hotkey(combo, os_name="macos")
        mods = ", ".join(OSASCRIPT_MODIFIERS[m] for m in MODIFIER_ORDER if m in spec.modifiers)
        using = f" using {{{mods}}}" if mods else ""
        script = f'tell application "System Events" to keystroke "{spec.key}"{using}'
        try:
            result = self._run(["osascript", "-e", script], capture_output=True)
        except (OSError, subprocess.SubprocessError) as exc:
            raise PasteError("osascript_failed", str(exc)) from exc
        if result.returncode != 0:
            raise PasteError("osascript_failed", (result.stderr or "").strip()[:200])
