"""[W] Global hotkeys with ``RegisterHotKey`` (rule 5.6-8).

``WM_HOTKEY`` arrives on the thread queue that registered it, so registration and the
``GetMessageW`` loop run on the same thread. Always uses ``MOD_NOREPEAT``. A combo
taken by another app becomes an explicit error (``wt doctor`` + notification), without
falling back to a keyboard hook.
"""

from __future__ import annotations

import ctypes
import threading
from collections.abc import Callable, Mapping
from typing import Any

from whisper_transcriber.desktop.base import HotkeyAction
from whisper_transcriber.desktop.hotkey_spec import HotkeyError, parse_hotkey, to_win32
from whisper_transcriber.desktop.windows import _win32
from whisper_transcriber.logging_setup import get_logger

log = get_logger("desktop.windows.hotkeys")

_FIRST_ID = 0xB000


class RegisterHotkeys:
    name = "registerhotkey"

    def __init__(self, *, user32: Any | None = None, kernel32: Any | None = None) -> None:
        self._user32 = user32
        self._kernel32 = kernel32
        self._thread: threading.Thread | None = None
        self._thread_id = 0
        self._ready = threading.Event()
        self.registered: dict[int, HotkeyAction] = {}
        self.errors: list[str] = []

    @property
    def u32(self) -> Any:
        if self._user32 is None:
            self._user32 = _win32.user32()
        return self._user32

    @property
    def k32(self) -> Any:
        if self._kernel32 is None:
            self._kernel32 = _win32.kernel32()
        return self._kernel32

    def start(
        self,
        bindings: Mapping[HotkeyAction, str],
        on_trigger: Callable[[HotkeyAction], None],
    ) -> list[str]:
        self.stop()
        wanted: list[tuple[HotkeyAction, str, int, int]] = []
        errors: list[str] = []
        for action, combo in bindings.items():
            if not combo:
                continue
            try:
                mods, vk = to_win32(parse_hotkey(combo, os_name="windows"))
            except HotkeyError as exc:
                errors.append(f"hotkeys.{action}: {exc}")
                continue
            wanted.append((action, combo, mods, vk))
        self.errors = errors
        if not wanted:
            return errors
        self._ready.clear()
        self._thread = threading.Thread(
            target=self._run, args=(wanted, on_trigger), name="hotkey", daemon=True
        )
        self._thread.start()
        self._ready.wait(timeout=2.0)
        return list(self.errors)

    def _run(
        self,
        wanted: list[tuple[HotkeyAction, str, int, int]],
        on_trigger: Callable[[HotkeyAction], None],
    ) -> None:
        self._thread_id = int(self.k32.GetCurrentThreadId())
        registered: dict[int, HotkeyAction] = {}
        for offset, (action, combo, mods, vk) in enumerate(wanted):
            hotkey_id = _FIRST_ID + offset
            if self.u32.RegisterHotKey(None, hotkey_id, mods, vk):
                registered[hotkey_id] = action
            else:
                message = f"hotkeys.{action}: '{combo}' is already in use by another application"
                self.errors.append(message)
                log.warning(message)
        self.registered = registered
        self._ready.set()
        if not registered:
            return
        try:
            msg = _win32.MSG()
            while True:
                result = self.u32.GetMessageW(ctypes.byref(msg), None, 0, 0)
                if result in (0, -1):
                    break
                if msg.message == _win32.WM_HOTKEY:
                    triggered_action = registered.get(int(msg.wParam))
                    if triggered_action is not None:
                        try:
                            on_trigger(triggered_action)
                        except Exception:
                            log.exception("hotkey callback failed")
        finally:
            for hotkey_id in registered:
                self.u32.UnregisterHotKey(None, hotkey_id)
            self.registered = {}

    def stop(self) -> None:
        thread, self._thread = self._thread, None
        if thread is None:
            return
        if thread.is_alive() and self._thread_id:
            self.u32.PostThreadMessageW(self._thread_id, _win32.WM_QUIT, 0, 0)
        thread.join(timeout=2.0)
