"""Keyboard-controller fallback for desktop paste."""

from __future__ import annotations

import importlib
import sys
from typing import Any

from whisper_transcriber.desktop.base import PasteError, PasteMethod
from whisper_transcriber.desktop.hotkey_spec import parse_hotkey


class PynputPaste:
    """Paste keystroke via ``pynput.keyboard.Controller`` (fallback; uses SendInput on Windows)."""

    name: PasteMethod = "pynput"

    def __init__(self, keyboard_module: Any | None = None) -> None:
        self._keyboard = keyboard_module

    def _module(self) -> Any:
        if self._keyboard is None:
            importlib.import_module("pynput")
            keyboard = sys.modules["pynput"].keyboard

            self._keyboard = keyboard
        return self._keyboard

    def available(self) -> bool:
        try:
            self._module()
        except (ImportError, OSError, RuntimeError):
            return False
        return True

    def send(self, combo: str) -> None:
        keyboard = self._module()
        spec = parse_hotkey(combo, os_name="macos")
        names = {"ctrl": "ctrl", "shift": "shift", "alt": "alt", "cmd": "cmd"}
        mods = [
            getattr(keyboard.Key, names[m])
            for m in ("ctrl", "shift", "alt", "cmd")
            if m in spec.modifiers
        ]
        key = getattr(keyboard.Key, spec.key, None) or spec.key
        controller = keyboard.Controller()
        try:
            for mod in mods:
                controller.press(mod)
            controller.press(key)
            controller.release(key)
            for mod in reversed(mods):
                controller.release(mod)
        except Exception as exc:
            raise PasteError("pynput_failed", str(exc)) from exc
