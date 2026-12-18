from __future__ import annotations

import sys
from pathlib import Path

import platformdirs.windows as win
import pytest

from whisper_transcriber import paths
from whisper_transcriber.paths import APP_NAME, current_os, resolve_paths


@pytest.fixture
def fake_home(isolated_app_dirs: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Temporary HOME without any XDG variables (pure OS defaults)."""
    for var in ("XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME", "XDG_RUNTIME_DIR"):
        monkeypatch.delenv(var, raising=False)
    return isolated_app_dirs


def _expected_home_path(home: Path, *parts: str) -> Path:
    return Path(str(home)).joinpath(*parts)


def test_current_os_maps_sys_platform() -> None:
    assert current_os("linux") == "linux"
    assert current_os("win32") == "windows"
    assert current_os("darwin") == "macos"
    assert current_os() in {"linux", "windows", "macos"}


def test_linux_paths_unchanged(fake_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("XDG_RUNTIME_DIR", "/run/user/1000")
    resolved = resolve_paths("linux")

    # Mesmos caminhos da v1: ~/.config/whisper-transcriber e ~/.local/share/whisper-transcriber
    assert Path(resolved.config_dir).parts[-2:] == (".config", APP_NAME)
    assert Path(resolved.data_dir).parts[-3:] == (".local", "share", APP_NAME)
    assert str(fake_home) in str(resolved.config_dir)
    assert str(fake_home) in str(resolved.data_dir)
    assert Path(resolved.log_dir).parts[-3:] == ("state", APP_NAME, "log")
    assert resolved.runtime_dir.as_posix() == f"/run/user/1000/{APP_NAME}"
    assert resolved.config_file.name == "config.toml"
    assert resolved.history_db.name == "history.sqlite3"


def test_linux_runtime_without_xdg_falls_back_to_tmp(fake_home: Path) -> None:
    resolved = resolve_paths("linux")
    assert resolved.runtime_dir.name.startswith(f"{APP_NAME}-")


def test_windows_paths_use_localappdata(
    fake_home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    local = tmp_path / "AppData" / "Local"
    monkeypatch.setenv("LOCALAPPDATA", str(local))
    # Fora do Windows o platformdirs resolve via ctypes/registro; simulamos a pasta do usuário.

    monkeypatch.setattr(
        win, "get_win_folder", lambda name: str(local) if "LOCAL" in name else str(tmp_path)
    )
    resolved = resolve_paths("windows")

    assert resolved.config_dir == Path(str(local)) / APP_NAME
    assert resolved.data_dir == Path(str(local)) / APP_NAME
    assert resolved.log_dir == Path(str(local)) / APP_NAME / "Logs"
    assert resolved.runtime_dir == Path(str(local)) / "Temp" / APP_NAME


def test_macos_paths_use_application_support(fake_home: Path) -> None:
    resolved = resolve_paths("macos")
    support = _expected_home_path(fake_home, "Library", "Application Support", APP_NAME)

    assert Path(resolved.config_dir) == support
    assert Path(resolved.data_dir) == support
    assert Path(resolved.log_dir) == _expected_home_path(fake_home, "Library", "Logs", APP_NAME)


def test_ensure_creates_directories(tmp_path: Path) -> None:
    app_paths = paths.AppPaths(
        config_dir=tmp_path / "c",
        data_dir=tmp_path / "d",
        log_dir=tmp_path / "l",
        runtime_dir=tmp_path / "r",
    ).ensure()
    assert all(
        p.is_dir()
        for p in (
            app_paths.config_dir,
            app_paths.data_dir,
            app_paths.log_dir,
            app_paths.runtime_dir,
        )
    )
    assert set(app_paths.as_dict()) >= {"config_dir", "data_dir", "log_dir", "runtime_dir"}
