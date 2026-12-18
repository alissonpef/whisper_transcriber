"""[M] Global hotkeys with ``pynput`` (``GlobalHotKeys``) and Accessibility check (RF-37).

Without Accessibility/Input Monitoring the listener receives no keys. Instead of failing
silently, the backend returns the error with the exact path in System Settings; the app
keeps working via ``wt trigger`` and the popup button.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from whisper_transcriber.desktop.base import HotkeyAction
from whisper_transcriber.desktop.hotkeys import PynputHotkeys
from whisper_transcriber.desktop.macos.permissions import (
    accessibility_trusted,
    missing_permission_message,
)


class MacHotkeys(PynputHotkeys):
    def __init__(
        self,
        *,
        keyboard_module: Any | None = None,
        trusted: Callable[[], bool | None] = accessibility_trusted,
    ) -> None:
        super().__init__(os_name="macos", keyboard_module=keyboard_module)
        self._trusted = trusted

    def start(
        self,
        bindings: Mapping[HotkeyAction, str],
        on_trigger: Callable[[HotkeyAction], None],
    ) -> list[str]:
        errors = super().start(bindings, on_trigger)
        if self._trusted() is False:
            errors.append(
                "hotkeys inactive: "
                + missing_permission_message("accessibility")
                + " (and Input Monitoring). Use `wt trigger dictate` in the meantime."
            )
        return errors
