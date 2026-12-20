"""[M] macOS permissions (RF-37): Accessibility, Input Monitoring, and Microphone.

Never raises an exception: the app operates in clipboard mode if permission is missing.
Permissions apply to the host app running the process (Terminal, iTerm, VS Code), not
the venv ``python`` (R23).
"""

from __future__ import annotations

import importlib
import logging
from typing import Any

from whisper_transcriber.logging_setup import redacted_exception

SETTINGS_PATH = "System Settings -> Privacy & Security"
PERMISSION_PANES = {
    "accessibility": "Accessibility",
    "input_monitoring": "Input Monitoring",
    "microphone": "Microphone",
}


_logger = logging.getLogger(__name__)


def accessibility_trusted(*, listener: Any | None = None, quartz: Any | None = None) -> bool | None:
    """``True``/``False``; ``None`` = could not check.

    Checks ``AXIsProcessTrusted`` via ``Quartz`` first (avoids importing ``pynput`` during
    backend discovery) and falls back to ``pynput`` (``IS_TRUSTED``) when unavailable.
    """
    if listener is None:
        try:
            q = quartz if quartz is not None else importlib.import_module("Quartz")
            return bool(q.AXIsProcessTrusted())
        except Exception as exc:  # Keep macOS accessibility probe failures inside this boundary.
            _logger.debug(
                "Macos accessibility probe failed (%s)",
                type(exc).__name__,
                exc_info=redacted_exception(exc),
            )
    try:
        if listener is None:
            listener = importlib.import_module("pynput.keyboard").Listener
        trusted = getattr(listener, "IS_TRUSTED", None)
        if trusted is not None:
            return bool(trusted)
    except Exception as exc:  # Keep macOS accessibility probe failures inside this boundary.
        _logger.debug(
            "Macos accessibility probe failed (%s)",
            type(exc).__name__,
            exc_info=redacted_exception(exc),
        )
    try:
        if quartz is None:
            quartz = importlib.import_module("Quartz")
        return bool(quartz.AXIsProcessTrusted())
    except Exception as exc:  # Keep macOS accessibility probe failures inside this boundary.
        _logger.debug(
            "Macos accessibility probe failed (%s)",
            type(exc).__name__,
            exc_info=redacted_exception(exc),
        )
        return None


def missing_permission_message(permission: str) -> str:
    pane = PERMISSION_PANES.get(permission, permission)
    return f"{SETTINGS_PATH} -> {pane}: authorize the terminal/app running whisper-transcriber"


def microphone_ok(*, sd_module: Any | None = None) -> bool | None:
    """Try opening the microphone briefly; ``None`` = PortAudio unavailable."""
    try:
        sd = sd_module
        if sd is None:
            sd = importlib.import_module("sounddevice")
        stream = sd.InputStream(samplerate=16_000, channels=1, dtype="float32")
        stream.start()
        stream.stop()
        stream.close()
    except OSError:
        return None
    except Exception as exc:  # Keep macOS microphone probe failures inside this boundary.
        _logger.debug(
            "Macos microphone probe failed (%s)",
            type(exc).__name__,
            exc_info=redacted_exception(exc),
        )
        return False
    else:
        return True
