"""``wt autostart``: selects the OS backend and command to register (RF-27).

The command uses absolute paths from the current environment, never ``PATH``: on Windows,
``wt`` on ``PATH`` is usually Windows Terminal (D-023). Preference order:

- [W] ``<venv>\\Scripts\\wtw.exe run --tray`` (gui-script: no console window); otherwise
  ``pythonw.exe -m whisper_transcriber run --tray``;
- [L]/[M] ``<venv>/bin/wt run --tray``; otherwise ``python -m whisper_transcriber run --tray``.
"""

from __future__ import annotations

import importlib
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from whisper_transcriber.desktop.base import Autostart, AutostartError, OSName

__all__ = ["AutostartError", "autostart_backend", "autostart_command", "describe"]

RUN_ARGS = ("run", "--tray")


def autostart_command(os_name: OSName, *, executable: str | None = None) -> list[str]:
    python = Path(executable or sys.executable)
    scripts = python.parent
    if os_name == "windows":
        launcher = scripts / "wtw.exe"
        if launcher.is_file():
            return [str(launcher), *RUN_ARGS]
        pythonw = scripts / "pythonw.exe"
        runner = pythonw if pythonw.is_file() else python
        return [str(runner), "-m", "whisper_transcriber", *RUN_ARGS]
    launcher = scripts / "wt"
    if launcher.is_file():
        return [str(launcher), *RUN_ARGS]
    return [str(python), "-m", "whisper_transcriber", *RUN_ARGS]


def autostart_backend(os_name: OSName) -> Autostart:
    if os_name == "windows":
        return cast(
            Autostart,
            importlib.import_module(
                "whisper_transcriber.desktop.windows.autostart"
            ).RunKeyAutostart(),
        )
    if os_name == "macos":
        return cast(
            Autostart,
            importlib.import_module(
                "whisper_transcriber.desktop.macos.autostart"
            ).LaunchAgentAutostart(),
        )

    return cast(
        Autostart,
        importlib.import_module(
            "whisper_transcriber.desktop.linux.autostart"
        ).DesktopEntryAutostart(),
    )


def describe(backend: Autostart) -> dict[str, str]:
    """Where autostart lives and the registered command (``wt autostart status``)."""
    location = getattr(backend, "location", "")
    current: Sequence[str] | str | None = getattr(backend, "registered_command", lambda: None)()
    command = current if isinstance(current, str) else " ".join(current or ())
    return {"location": str(location), "command": command}
