"""[L] Autostart via ``$XDG_CONFIG_HOME/autostart/whisper-transcriber.desktop`` (RF-27)."""

from __future__ import annotations

import os
import shlex
from collections.abc import Mapping, Sequence
from pathlib import Path

from whisper_transcriber.config import ICON_PATH

FILE_NAME = "whisper-transcriber.desktop"
LEGACY_FILE_NAME = "whisper-daemon.desktop"  # v1
_RESERVED = set(" \t\n\"'\\><~|&;$*?#()`")


def _quote_arg(arg: str) -> str:
    """Rules for the ``Exec`` field (Desktop Entry Spec 1.5)."""
    arg = arg.replace("%", "%%")
    if arg and not (set(arg) & _RESERVED):
        return arg
    escaped = "".join("\\" + c if c in '"`$\\' else c for c in arg)
    return f'"{escaped}"'


def desktop_exec(command: Sequence[str]) -> str:
    return " ".join(_quote_arg(arg) for arg in command)


def parse_exec(value: str) -> list[str]:
    """Approximate inverse of :func:`desktop_exec` (for ``status`` only)."""
    return [part.replace("%%", "%") for part in shlex.split(value)]


def autostart_dir(env: Mapping[str, str] | None = None) -> Path:
    env = os.environ if env is None else env
    base = env.get("XDG_CONFIG_HOME", "").strip()
    root = Path(base) if base and Path(base).is_absolute() else Path.home() / ".config"
    return root / "autostart"


class DesktopEntryAutostart:
    def __init__(self, directory: Path | None = None, *, icon: Path = ICON_PATH) -> None:
        self.directory = directory or autostart_dir()
        self.icon = icon

    @property
    def location(self) -> Path:
        return self.directory / FILE_NAME

    def enable(self, command: Sequence[str]) -> Path:
        self.directory.mkdir(parents=True, exist_ok=True)
        (self.directory / LEGACY_FILE_NAME).unlink(missing_ok=True)
        content = "\n".join(
            [
                "[Desktop Entry]",
                "Version=1.0",
                "Type=Application",
                "Name=Whisper Transcriber",
                "Comment=Voice dictation and questions (wt run --tray)",
                f"Exec={desktop_exec(command)}",
                f"Icon={self.icon}",
                "Terminal=false",
                "Hidden=false",
                "NoDisplay=false",
                "X-GNOME-Autostart-enabled=true",
                "StartupNotify=false",
                "",
            ]
        )
        tmp = self.location.with_suffix(".tmp")
        tmp.write_text(content, encoding="utf-8")
        tmp.replace(self.location)
        return self.location

    def disable(self) -> bool:
        removed = False
        for name in (FILE_NAME, LEGACY_FILE_NAME):
            path = self.directory / name
            if path.exists():
                path.unlink()
                removed = True
        return removed

    def status(self) -> bool:
        if not self.location.is_file():
            return False
        text = self.location.read_text(encoding="utf-8", errors="replace")
        hidden = any(line.strip().lower() == "hidden=true" for line in text.splitlines())
        return not hidden

    def registered_command(self) -> list[str] | None:
        if not self.location.is_file():
            return None
        for line in self.location.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("Exec="):
                return parse_exec(line[len("Exec=") :])
        return None
