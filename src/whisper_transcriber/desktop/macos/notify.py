"""[M] Notifications with ``osascript -e 'display notification ...'`` (never raises)."""

from __future__ import annotations

import subprocess

from whisper_transcriber.desktop.linux._run import Runner, default_runner
from whisper_transcriber.logging_setup import get_logger

log = get_logger("desktop.macos.notify")


def applescript_string(text: str) -> str:
    """Safe AppleScript string literal: escape ``\\`` and ``"``; newlines become spaces."""
    flat = " ".join(text.split())
    return '"' + flat.replace("\\", "\\\\").replace('"', '\\"') + '"'


class OsascriptNotifier:
    def __init__(self, *, runner: Runner | None = None) -> None:
        self._run = runner or default_runner

    def notify(self, title: str, body: str) -> bool:
        script = (
            f"display notification {applescript_string(body)} "
            f"with title {applescript_string(title)}"
        )
        try:
            result = self._run(["osascript", "-e", script], capture_output=True)
        except (OSError, subprocess.SubprocessError):
            return False
        return result.returncode == 0
