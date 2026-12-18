"""[M] Autostart via LaunchAgent ``~/Library/LaunchAgents/<label>.plist`` (RF-27, R23).

``launchd`` runs the command at login (``RunAtLoad``). Started this way, the process
does not inherit Terminal permissions: Accessibility and Microphone may be requested
again for the venv ``python`` (R23; see README).
"""

from __future__ import annotations

import plistlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

LABEL = "io.github.alissonpef.whisper-transcriber"


def launch_agents_dir(home: Path | None = None) -> Path:
    return (home or Path.home()) / "Library" / "LaunchAgents"


def plist_payload(command: Sequence[str], *, log_dir: Path | None = None) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "Label": LABEL,
        "ProgramArguments": list(command),
        "RunAtLoad": True,
        "KeepAlive": False,
        "ProcessType": "Interactive",
    }
    if log_dir is not None:  # stdout/stderr do launchd (o app loga no app.log)
        payload["StandardOutPath"] = str(log_dir / "launchd.out.log")
        payload["StandardErrorPath"] = str(log_dir / "launchd.err.log")
    return payload


class LaunchAgentAutostart:
    def __init__(self, directory: Path | None = None, *, log_dir: Path | None = None) -> None:
        self.directory = directory or launch_agents_dir()
        self.log_dir = log_dir

    @property
    def location(self) -> Path:
        return self.directory / f"{LABEL}.plist"

    def enable(self, command: Sequence[str]) -> Path:
        self.directory.mkdir(parents=True, exist_ok=True)
        tmp = self.location.with_suffix(".tmp")
        with tmp.open("wb") as fh:
            plistlib.dump(plist_payload(command, log_dir=self.log_dir), fh)
        tmp.replace(self.location)
        return self.location

    def disable(self) -> bool:
        if not self.location.exists():
            return False
        self.location.unlink()
        return True

    def _load(self) -> dict[str, Any] | None:
        try:
            with self.location.open("rb") as fh:
                data = plistlib.load(fh)
        except (OSError, plistlib.InvalidFileException, ValueError):
            return None
        return data if isinstance(data, dict) else None

    def status(self) -> bool:
        data = self._load()
        return bool(data and data.get("RunAtLoad") and not data.get("Disabled", False))

    def registered_command(self) -> list[str] | None:
        data = self._load()
        args = data.get("ProgramArguments") if data else None
        return [str(a) for a in args] if isinstance(args, list) else None
