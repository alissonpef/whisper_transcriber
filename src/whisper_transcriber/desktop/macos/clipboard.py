"""[M] Clipboard via ``NSPasteboard`` (pyobjc/AppKit), with ``pbcopy``/``pbpaste`` fallback.

With ``private=True`` text is written with ``org.nspasteboard.ConcealedType`` and
``TransientType`` (clipboard manager convention): they do not save the dictation in
history. ``AppKit`` is only imported inside this class (rule 5.6-10).
"""

from __future__ import annotations

import importlib
import subprocess
import sys
from typing import Any

from whisper_transcriber.desktop.linux._run import Runner, default_runner
from whisper_transcriber.logging_setup import get_logger, redacted_exception

log = get_logger("desktop.macos.clipboard")

CONCEALED_TYPE = "org.nspasteboard.ConcealedType"
TRANSIENT_TYPE = "org.nspasteboard.TransientType"
STRING_TYPE = "public.utf8-plain-text"  # = NSPasteboardTypeString


class NSPasteboardClipboard:
    tool = "NSPasteboard"

    def __init__(
        self,
        *,
        private: bool = True,
        appkit: Any | None = None,
        runner: Runner | None = None,
    ) -> None:
        self.private = private
        self._appkit = appkit
        self._run = runner or default_runner
        self._failed = False  # When AppKit is unavailable, use pbcopy/pbpaste.

    def _board(self) -> Any | None:
        if self._failed:
            return None
        try:
            if self._appkit is None:
                importlib.import_module("AppKit")
                AppKit = sys.modules["AppKit"]

                self._appkit = AppKit
            return self._appkit.NSPasteboard.generalPasteboard()
        except Exception as exc:  # Keep native clipboard probe failures inside this boundary.
            log.info(
                "Native clipboard probe failed (%s)",
                type(exc).__name__,
                exc_info=redacted_exception(exc),
            )
            self._failed = True
            return None

    def read(self) -> str:
        board = self._board()
        if board is not None:
            try:
                value = board.stringForType_(STRING_TYPE)
                return str(value) if value is not None else ""
            except Exception:
                log.debug("NSPasteboard read failed", exc_info=True)
        return self._pbpaste()

    def write(self, text: str) -> bool:
        board = self._board()
        if board is not None:
            try:
                board.clearContents()
                ok = bool(board.setString_forType_(text, STRING_TYPE))
                if ok and self.private:
                    for marker in (CONCEALED_TYPE, TRANSIENT_TYPE):
                        board.setString_forType_("", marker)
                if ok:
                    return True
            except Exception:
                log.debug("NSPasteboard write failed", exc_info=True)
        return self._pbcopy(text)

    def _pbpaste(self) -> str:
        try:
            result = self._run(["pbpaste"], capture_output=True)
        except (OSError, subprocess.SubprocessError):
            return ""
        return result.stdout if result.returncode == 0 else ""

    def _pbcopy(self, text: str) -> bool:
        try:
            result = self._run(["pbcopy"], input=text)
        except (OSError, subprocess.SubprocessError):
            return False
        return result.returncode == 0
