"""[L] Notifications with ``notify-send`` (never raises an exception)."""

from __future__ import annotations

import subprocess

from whisper_transcriber.desktop.linux._run import Runner, Which, default_runner, default_which
from whisper_transcriber.logging_setup import get_logger

log = get_logger("desktop.linux.notify")


class NotifySend:
    def __init__(self, *, runner: Runner | None = None, which: Which | None = None) -> None:
        self._run = runner or default_runner
        self._which = which or default_which

    def available(self) -> bool:
        return self._which("notify-send") is not None

    def notify(self, title: str, body: str) -> bool:
        if not self.available():
            log.info("notification (no notify-send): %s", title)
            return False
        try:
            result = self._run(
                ["notify-send", "--app-name=whisper-transcriber", title, body],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except (OSError, subprocess.SubprocessError):
            return False
        return result.returncode == 0
