"""[W] Autostart via value in ``HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\Run`` (RF-27).

``winreg`` is stdlib and only imported here (rule 5.6-10). The command line is built with
``subprocess.list2cmdline`` (quotes paths with spaces) and must fit in 260 characters (A2.15).
"""

from __future__ import annotations

import importlib
import subprocess
from collections.abc import Sequence
from typing import Any

from whisper_transcriber.desktop.base import APP_ID, AutostartError

RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
MAX_COMMAND_CHARS = 260


def command_line(command: Sequence[str]) -> str:
    """Registry command line; fails if longer than :data:`MAX_COMMAND_CHARS`."""
    line = subprocess.list2cmdline(list(command))
    if len(line) > MAX_COMMAND_CHARS:
        raise AutostartError(
            f"autostart command is {len(line)} characters (max {MAX_COMMAND_CHARS}): "
            "move the project to a shorter path"
        )
    return line


def _import_winreg() -> Any:
    winreg = importlib.import_module("winreg")

    return winreg


class RunKeyAutostart:
    def __init__(
        self,
        *,
        key_path: str = RUN_KEY,
        value_name: str = APP_ID,
        winreg_module: Any | None = None,
    ) -> None:
        self.key_path = key_path
        self.value_name = value_name
        self._winreg = winreg_module

    @property
    def location(self) -> str:
        return f"HKCU\\{self.key_path}\\{self.value_name}"

    def _reg(self) -> Any:
        if self._winreg is None:
            self._winreg = _import_winreg()
        return self._winreg

    def enable(self, command: Sequence[str]) -> str:
        line = command_line(command)
        reg = self._reg()
        try:
            with reg.CreateKeyEx(reg.HKEY_CURRENT_USER, self.key_path, 0, reg.KEY_SET_VALUE) as key:
                reg.SetValueEx(key, self.value_name, 0, reg.REG_SZ, line)
        except OSError as exc:
            raise AutostartError(f"could not write {self.location}: {exc}") from exc
        return line

    def disable(self) -> bool:
        reg = self._reg()
        try:
            with reg.OpenKey(reg.HKEY_CURRENT_USER, self.key_path, 0, reg.KEY_SET_VALUE) as key:
                reg.DeleteValue(key, self.value_name)
        except FileNotFoundError:
            return False
        except OSError as exc:
            raise AutostartError(f"could not remove {self.location}: {exc}") from exc
        return True

    def registered_command(self) -> str | None:
        reg = self._reg()
        try:
            with reg.OpenKey(reg.HKEY_CURRENT_USER, self.key_path, 0, reg.KEY_QUERY_VALUE) as key:
                value, _kind = reg.QueryValueEx(key, self.value_name)
        except OSError:
            return None
        return str(value)

    def status(self) -> bool:
        return self.registered_command() is not None
