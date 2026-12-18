"""[W] Win32 ``CF_UNICODETEXT`` clipboard via ``ctypes`` (RF-42).

- ``OpenClipboard`` fails if another app has the clipboard open: 5 retries every 20 ms.
- With ``private=True`` dictation is written with formats that exclude it from
  Clipboard History (Win+V) and cloud sync.
"""

from __future__ import annotations

import ctypes
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from whisper_transcriber.desktop.windows import _win32
from whisper_transcriber.logging_setup import get_logger

log = get_logger("desktop.windows.clipboard")

EXCLUDE_FORMAT = "ExcludeClipboardContentFromMonitorProcessing"
PRIVATE_FORMATS = (
    (EXCLUDE_FORMAT, 0),
    ("CanIncludeInClipboardHistory", 0),
    ("CanUploadToCloudClipboard", 0),
)


@dataclass(frozen=True, slots=True)
class ClipboardRetry:
    attempts: int = 5
    delay_s: float = 0.02


class Win32Clipboard:
    def __init__(
        self,
        *,
        private: bool = True,
        user32: Any | None = None,
        kernel32: Any | None = None,
        retry: ClipboardRetry | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.private = private
        self._user32 = user32
        self._kernel32 = kernel32
        retry = retry or ClipboardRetry()
        self.retries = retry.attempts
        self.delay_s = retry.delay_s
        self._sleep = sleep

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

    def _open(self) -> bool:
        for attempt in range(self.retries):
            if self.u32.OpenClipboard(None):
                return True
            if attempt < self.retries - 1:
                self._sleep(self.delay_s)
        log.warning("OpenClipboard failed %d times (clipboard busy)", self.retries)
        return False

    def read(self) -> str:
        if not self._open():
            return ""
        try:
            handle = self.u32.GetClipboardData(_win32.CF_UNICODETEXT)
            if not handle:
                return ""
            pointer = self.k32.GlobalLock(handle)
            if not pointer:
                return ""
            try:
                return ctypes.wstring_at(pointer)
            finally:
                self.k32.GlobalUnlock(handle)
        finally:
            self.u32.CloseClipboard()

    def _alloc(self, data: bytes) -> Any:
        handle = self.k32.GlobalAlloc(_win32.GMEM_MOVEABLE, len(data))
        if not handle:
            return None
        pointer = self.k32.GlobalLock(handle)
        if not pointer:
            self.k32.GlobalFree(handle)
            return None
        try:
            ctypes.memmove(pointer, data, len(data))
        finally:
            self.k32.GlobalUnlock(handle)
        return handle

    def write(self, text: str) -> bool:
        handle = self._alloc(text.encode("utf-16-le") + b"\x00\x00")
        if handle is None:
            return False
        if not self._open():
            self.k32.GlobalFree(handle)
            return False
        try:
            self.u32.EmptyClipboard()
            if not self.u32.SetClipboardData(_win32.CF_UNICODETEXT, handle):
                self.k32.GlobalFree(handle)  # Ownership has not transferred to the clipboard.
                return False
            if self.private:
                self._mark_private()
            return True
        finally:
            self.u32.CloseClipboard()

    def _mark_private(self) -> None:
        for name, value in PRIVATE_FORMATS:
            fmt = self.u32.RegisterClipboardFormatW(name)
            data = self._alloc(int(value).to_bytes(4, "little"))
            if not fmt or data is None:
                continue
            if not self.u32.SetClipboardData(fmt, data):
                self.k32.GlobalFree(data)
