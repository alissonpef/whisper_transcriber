"""[W] Ctrl+V with ``SendInput`` (rule 5.6-7, RF-35, RF-36).

- First releases Shift/Alt/Win that the user is still holding from the hotkey (otherwise
  it becomes Ctrl+Shift+V).
- Single ``SendInput`` with the combo events; ``cbSize = sizeof(INPUT)`` (40 on x64).
- Return value smaller than the event count = blocked (UIPI) -> ``sendinput_blocked``.
- Elevated target (admin app) while we are not -> clipboard only (UIPI fails silently:
  ``SendInput`` returns success and nothing happens).
"""

from __future__ import annotations

import ctypes
from collections.abc import Callable
from typing import Any

from whisper_transcriber.desktop.base import PasteError
from whisper_transcriber.desktop.hotkey_spec import MODIFIER_ORDER, parse_hotkey, to_win32
from whisper_transcriber.desktop.windows import _win32
from whisper_transcriber.logging_setup import get_logger

log = get_logger("desktop.windows.paste")

_MOD_VK = {
    "ctrl": _win32.VK_CONTROL,
    "shift": _win32.VK_SHIFT,
    "alt": _win32.VK_MENU,
    "cmd": _win32.VK_LWIN,
}
_RELEASE_FIRST = (_win32.VK_SHIFT, _win32.VK_MENU, _win32.VK_LWIN, _win32.VK_RWIN)


class SendInputPaste:
    name = "sendinput"

    def __init__(
        self,
        *,
        user32: Any | None = None,
        self_elevated: bool = False,
        target_elevated: Callable[[], bool | None] | None = None,
        skip_elevated: bool = True,
    ) -> None:
        self._user32 = user32
        self.self_elevated = self_elevated
        self._target_elevated = target_elevated
        self.skip_elevated = skip_elevated
        self.target_hwnd: int | None = None

    @property
    def u32(self) -> Any:
        if self._user32 is None:
            self._user32 = _win32.user32()
        return self._user32

    def available(self) -> bool:
        return True

    def remember_target(self) -> None:
        """RF-35: focused window at recording start (for diagnostics)."""
        self.target_hwnd = int(self.u32.GetForegroundWindow() or 0)

    def precheck(self) -> str | None:
        if not self.skip_elevated or self.self_elevated:
            return None
        check = self._target_elevated or self._default_target_elevated
        try:
            elevated = check()
        except Exception:
            log.debug("elevation check failed", exc_info=True)
            return None
        return "elevated_target" if elevated else None

    def _default_target_elevated(self) -> bool | None:
        pid = _win32.foreground_pid(self.u32)
        return _win32.process_elevated(pid) if pid else None

    def held_modifiers(self) -> list[int]:
        held = []
        for vk in _RELEASE_FIRST:
            if int(self.u32.GetAsyncKeyState(vk)) & 0x8000:
                held.append(vk)
        return held

    def events_for(self, combo: str) -> list[_win32.INPUT]:
        spec = parse_hotkey(combo, os_name="windows")
        _mods, key_vk = to_win32(spec)
        mods = [_MOD_VK[m] for m in MODIFIER_ORDER if m in spec.modifiers]
        events = [_win32.key_input(vk) for vk in mods]
        events += [_win32.key_input(key_vk), _win32.key_input(key_vk, up=True)]
        events += [_win32.key_input(vk, up=True) for vk in reversed(mods)]
        return events

    def _send(self, events: list[_win32.INPUT]) -> int:
        array = (_win32.INPUT * len(events))(*events)
        return int(self.u32.SendInput(len(events), array, ctypes.sizeof(_win32.INPUT)))

    def send(self, combo: str) -> None:
        held = self.held_modifiers()
        if held:
            self._send([_win32.key_input(vk, up=True) for vk in held])
        events = self.events_for(combo)
        sent = self._send(events)
        if sent < len(events):
            raise PasteError("sendinput_blocked", f"{sent}/{len(events)} events")
