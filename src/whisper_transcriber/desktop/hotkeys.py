"""Hotkey handling shared by desktop systems."""

from __future__ import annotations

import importlib
import logging
from collections.abc import Callable, Mapping
from typing import Any

from whisper_transcriber.desktop.base import HotkeyAction, HotkeyBackendName
from whisper_transcriber.desktop.hotkey_spec import HotkeyError, parse_hotkey, to_pynput
from whisper_transcriber.logging_setup import redacted_exception

_logger = logging.getLogger(__name__)


class ExternalHotkeys:
    """The DE/compositor calls ``wt trigger`` (Wayland, scripts, AutoHotkey...)."""

    name: HotkeyBackendName = "external"

    def start(
        self,
        _bindings: Mapping[HotkeyAction, str],
        _on_trigger: Callable[[HotkeyAction], None],
        /,
    ) -> list[str]:
        return []

    def stop(self) -> None:
        return None


class PynputHotkeys:
    """``pynput.keyboard.GlobalHotKeys`` in its own thread ([L] X11, [M], fallback [W])."""

    name: HotkeyBackendName = "pynput"

    def __init__(self, *, os_name: str = "linux", keyboard_module: Any | None = None) -> None:
        self.os_name = os_name
        self._keyboard = keyboard_module
        self._listener: Any | None = None

    def start(
        self,
        bindings: Mapping[HotkeyAction, str],
        on_trigger: Callable[[HotkeyAction], None],
    ) -> list[str]:
        errors: list[str] = []
        mapping: dict[str, Callable[[], None]] = {}
        for action, combo in bindings.items():
            if not combo:
                continue
            try:
                spec = parse_hotkey(combo, os_name=self.os_name)
            except HotkeyError as exc:
                errors.append(f"hotkeys.{action}: {exc}")
                continue
            mapping[to_pynput(spec)] = _bind(on_trigger, action)
        if not mapping:
            return errors
        try:
            keyboard = self._keyboard
            if keyboard is None:
                keyboard = importlib.import_module("pynput").keyboard
            self._listener = keyboard.GlobalHotKeys(mapping)
            self._listener.daemon = True
            self._listener.start()
        except Exception as exc:  # Keep global hotkey registration failures inside this boundary.
            _logger.debug(
                "Global hotkey registration failed (%s)",
                type(exc).__name__,
                exc_info=redacted_exception(exc),
            )
            errors.append(f"pynput unavailable: {exc}")
        return errors

    def stop(self) -> None:
        listener, self._listener = self._listener, None
        if listener is not None:
            listener.stop()


def _bind(on_trigger: Callable[[HotkeyAction], None], action: HotkeyAction) -> Callable[[], None]:
    return lambda: on_trigger(action)
