"""OS-specific paths via ``platformdirs`` (RF-40).

Linux keeps v1 paths (``~/.config`` and ``~/.local/share``); Windows uses
``%LOCALAPPDATA%`` and macOS uses ``~/Library/Application Support``.
"""

from __future__ import annotations

import importlib
import os
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, cast

from platformdirs.api import PlatformDirsABC
from platformdirs.unix import Unix

APP_NAME = "whisper-transcriber"

OSName = Literal["linux", "windows", "macos"]


def current_os(platform: str | None = None) -> OSName:
    """Normalize ``sys.platform`` to ``linux`` | ``windows`` | ``macos``."""
    value = platform if platform is not None else sys.platform
    if value == "win32":
        return "windows"
    if value == "darwin":
        return "macos"
    return "linux"


@dataclass(frozen=True, slots=True)
class AppPaths:
    """Application directories. Nothing here creates files; use :meth:`ensure`."""

    config_dir: Path
    data_dir: Path
    log_dir: Path
    runtime_dir: Path

    @property
    def config_file(self) -> Path:
        return self.config_dir / "config.toml"

    @property
    def glossary_file(self) -> Path:
        return self.config_dir / "hotwords.txt"

    @property
    def history_db(self) -> Path:
        return self.data_dir / "history.sqlite3"

    @property
    def voices_dir(self) -> Path:
        return self.data_dir / "voices"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def log_file(self) -> Path:
        return self.log_dir / "app.log"

    @property
    def pid_file(self) -> Path:
        return self.runtime_dir / "app.pid"

    @property
    def ipc_key_file(self) -> Path:
        return self.runtime_dir / "ipc.key"

    @property
    def ipc_socket(self) -> Path:
        return self.runtime_dir / "ipc.sock"

    def ensure(self) -> AppPaths:
        """Create the directories (runtime with 0700 on POSIX) and return ``self``."""
        for directory in (self.config_dir, self.data_dir, self.log_dir):
            directory.mkdir(parents=True, exist_ok=True)
        self.runtime_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        return self

    def as_dict(self) -> dict[str, str]:
        data = {key: str(value) for key, value in asdict(self).items()}
        data.update(
            config_file=str(self.config_file),
            glossary_file=str(self.glossary_file),
            history_db=str(self.history_db),
            voices_dir=str(self.voices_dir),
            log_file=str(self.log_file),
        )
        return data


def _dirs_for(os_name: OSName) -> PlatformDirsABC:
    # Select explicitly so tests can simulate other platforms independently of the host.
    if os_name == "windows":
        Windows = importlib.import_module("platformdirs.windows").Windows

        return cast(PlatformDirsABC, Windows(appname=APP_NAME, appauthor=False))
    if os_name == "macos":
        MacOS = importlib.import_module("platformdirs.macos").MacOS

        return cast(PlatformDirsABC, MacOS(appname=APP_NAME, appauthor=False))

    return Unix(appname=APP_NAME, appauthor=False)


def _runtime_dir(os_name: OSName, dirs: PlatformDirsABC) -> Path:
    if os_name == "linux":
        xdg_runtime = os.environ.get("XDG_RUNTIME_DIR", "").strip()
        if xdg_runtime.startswith("/"):
            return Path(xdg_runtime) / APP_NAME
        uid = os.getuid() if hasattr(os, "getuid") else 0
        return Path(tempfile.gettempdir()) / f"{APP_NAME}-{uid}"
    return Path(dirs.user_runtime_dir)


def resolve_paths(os_name: OSName | None = None) -> AppPaths:
    """Resolve default OS directories (defaults to current OS)."""
    target = os_name or current_os()
    dirs = _dirs_for(target)
    return AppPaths(
        config_dir=Path(dirs.user_config_dir),
        data_dir=Path(dirs.user_data_dir),
        log_dir=Path(dirs.user_log_dir),
        runtime_dir=_runtime_dir(target, dirs),
    )


def legacy_log_file() -> Path:
    """Location of v1 ``app.log`` (Linux), migrated on first ``wt run``."""
    return Path.home() / ".local" / "share" / APP_NAME / "app.log"
