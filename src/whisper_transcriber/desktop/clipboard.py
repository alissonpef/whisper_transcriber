"""Portable clipboard fallback."""

from __future__ import annotations

import importlib
import sys

from whisper_transcriber.logging_setup import get_logger, redacted_exception

log = get_logger(__name__)


class PyperclipClipboard:
    """Last-resort clipboard backend (``pyperclip``)."""

    def read(self) -> str:
        try:
            importlib.import_module("pyperclip")
            pyperclip = sys.modules["pyperclip"]

            return str(pyperclip.paste() or "")
        except Exception as exc:  # Keep clipboard read failures inside this boundary.
            log.debug(
                "Clipboard read failed (%s)", type(exc).__name__, exc_info=redacted_exception(exc)
            )
            return ""

    def write(self, text: str) -> bool:
        try:
            pyperclip = importlib.import_module("pyperclip")

            pyperclip.copy(text)
        except Exception as exc:  # Keep clipboard write failures inside this boundary.
            log.warning(
                "Clipboard write failed (%s)", type(exc).__name__, exc_info=redacted_exception(exc)
            )
            return False
        else:
            return True
