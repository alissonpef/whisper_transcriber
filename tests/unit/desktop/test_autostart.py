"""``wt autostart``: per-OS backends with fake fs/registry (RF-27)."""

from __future__ import annotations

import json
import plistlib
from pathlib import Path
from typing import Any

import pytest

from whisper_transcriber import cli
from whisper_transcriber.desktop.autostart import (
    AutostartError,
    autostart_backend,
    autostart_command,
    describe,
)
from whisper_transcriber.desktop.linux.autostart import (
    DesktopEntryAutostart,
    autostart_dir,
    desktop_exec,
    parse_exec,
)
from whisper_transcriber.desktop.macos.autostart import LABEL, LaunchAgentAutostart
from whisper_transcriber.desktop.windows.autostart import (
    MAX_COMMAND_CHARS,
    RunKeyAutostart,
    command_line,
)

CMD = ["/home/u/app/.venv/bin/wt", "run", "--tray"]


def test_linux_desktop_entry_written(tmp_path: Path) -> None:
    backend = DesktopEntryAutostart(tmp_path / "autostart", icon=Path("/x/icon.png"))
    assert not backend.status() and backend.registered_command() is None
    legacy = backend.directory / "whisper-daemon.desktop"
    legacy.parent.mkdir(parents=True)
    legacy.write_text("[Desktop Entry]\n", encoding="utf-8")

    path = backend.enable(CMD)
    assert path == backend.directory / "whisper-transcriber.desktop"
    text = path.read_text(encoding="utf-8")
    assert text.startswith("[Desktop Entry]\n")
    assert "Exec=/home/u/app/.venv/bin/wt run --tray\n" in text
    assert "Terminal=false" in text and f"Icon={Path('/x/icon.png')}" in text
    assert not legacy.exists()  # a entrada da v1 sai
    assert backend.status() and backend.registered_command() == CMD

    assert backend.enable(CMD) == path  # idempotente
    assert backend.disable() is True and not path.exists()
    assert backend.disable() is False and not backend.status()


def test_linux_exec_quoting_roundtrip() -> None:
    command = ["/home/u/my app/wt", "run", "--tray", "50%"]
    line = desktop_exec(command)
    assert line.startswith('"/home/u/my app/wt" run')
    assert parse_exec(line) == command


def test_linux_hidden_entry_is_disabled(tmp_path: Path) -> None:
    backend = DesktopEntryAutostart(tmp_path)
    backend.enable(CMD)
    backend.location.write_text(
        backend.location.read_text(encoding="utf-8").replace("Hidden=false", "Hidden=true"),
        encoding="utf-8",
    )
    assert not backend.status()


def test_linux_autostart_dir_honors_xdg(tmp_path: Path) -> None:
    assert autostart_dir({"XDG_CONFIG_HOME": str(tmp_path)}) == tmp_path / "autostart"
    assert autostart_dir({"XDG_CONFIG_HOME": "relative"}).name == "autostart"


def test_command_line_under_260_chars_windows() -> None:
    short = [r"C:\app\.venv\Scripts\wtw.exe", "run", "--tray"]
    assert command_line(short) == r"C:\app\.venv\Scripts\wtw.exe run --tray"
    spaced = [r"C:\My App\wtw.exe", "run", "--tray"]
    assert command_line(spaced) == r'"C:\My App\wtw.exe" run --tray'

    exact = ["C:\\" + "a" * (MAX_COMMAND_CHARS - len("C:\\ run --tray") - 1), "run", "--tray"]
    assert len(command_line(exact)) <= MAX_COMMAND_CHARS
    long = ["C:\\" + "a" * MAX_COMMAND_CHARS, "run", "--tray"]
    with pytest.raises(AutostartError, match="shorter path"):
        command_line(long)


class FakeWinreg:
    HKEY_CURRENT_USER = "HKCU"
    KEY_SET_VALUE = 2
    KEY_QUERY_VALUE = 1
    REG_SZ = 1

    def __init__(self) -> None:
        self.values: dict[tuple[str, str], str] = {}
        self.keys: set[str] = set()

    class _Key:
        def __init__(self, path: str) -> None:
            self.path = path

        def __enter__(self) -> FakeWinreg._Key:
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

    def CreateKeyEx(self, root: str, path: str, _r: int, _a: int) -> _Key:
        self.keys.add(path)
        return self._Key(path)

    def OpenKey(self, root: str, path: str, _r: int, _a: int) -> _Key:
        if path not in self.keys:
            raise FileNotFoundError(path)
        return self._Key(path)

    def SetValueEx(self, key: _Key, name: str, _r: int, _t: int, value: str) -> None:
        self.values[(key.path, name)] = value

    def QueryValueEx(self, key: _Key, name: str) -> tuple[str, int]:
        try:
            return self.values[(key.path, name)], 1
        except KeyError:
            raise FileNotFoundError(name) from None

    def DeleteValue(self, key: _Key, name: str) -> None:
        try:
            del self.values[(key.path, name)]
        except KeyError:
            raise FileNotFoundError(name) from None


def test_windows_run_key_with_fake_registry() -> None:
    reg = FakeWinreg()
    backend = RunKeyAutostart(winreg_module=reg)
    command = [r"C:\app\.venv\Scripts\wtw.exe", "run", "--tray"]
    assert not backend.status() and backend.disable() is False

    assert backend.enable(command) == r"C:\app\.venv\Scripts\wtw.exe run --tray"
    assert backend.status()
    assert backend.registered_command() == r"C:\app\.venv\Scripts\wtw.exe run --tray"
    assert backend.location.endswith(r"Run\whisper-transcriber")
    assert backend.disable() is True and not backend.status()
    assert backend.disable() is False


def test_windows_registry_write_failure_is_reported() -> None:
    class Broken(FakeWinreg):
        def CreateKeyEx(self, *a: Any) -> Any:
            raise PermissionError("denied")

    with pytest.raises(AutostartError, match="could not write"):
        RunKeyAutostart(winreg_module=Broken()).enable(["a.exe", "run"])


def test_macos_launchagent_plist(tmp_path: Path) -> None:
    backend = LaunchAgentAutostart(tmp_path / "LaunchAgents", log_dir=tmp_path / "logs")
    assert not backend.status()
    path = backend.enable(CMD)
    assert path.name == f"{LABEL}.plist"
    data = plistlib.loads(path.read_bytes())
    assert data["Label"] == LABEL and data["ProgramArguments"] == CMD
    assert data["RunAtLoad"] is True and data["KeepAlive"] is False
    assert backend.status() and backend.registered_command() == CMD
    assert backend.disable() is True and backend.disable() is False


def test_autostart_command_prefers_launchers(tmp_path: Path) -> None:
    scripts = tmp_path / "Scripts"
    scripts.mkdir()
    python = scripts / "python.exe"
    python.write_text("", encoding="utf-8")
    assert autostart_command("windows", executable=str(python)) == [
        str(python),
        "-m",
        "whisper_transcriber",
        "run",
        "--tray",
    ]
    (scripts / "pythonw.exe").write_text("", encoding="utf-8")
    assert autostart_command("windows", executable=str(python))[0].endswith("pythonw.exe")
    (scripts / "wtw.exe").write_text("", encoding="utf-8")
    assert autostart_command("windows", executable=str(python)) == [
        str(scripts / "wtw.exe"),
        "run",
        "--tray",
    ]

    (scripts / "wt").write_text("", encoding="utf-8")
    assert autostart_command("linux", executable=str(scripts / "python")) == [
        str(scripts / "wt"),
        "run",
        "--tray",
    ]


def test_backend_factory_picks_by_os() -> None:
    assert type(autostart_backend("linux")).__name__ == "DesktopEntryAutostart"
    assert type(autostart_backend("windows")).__name__ == "RunKeyAutostart"
    assert type(autostart_backend("macos")).__name__ == "LaunchAgentAutostart"
    assert describe(DesktopEntryAutostart(Path("/nonexistent")))["command"] == ""


def test_cli_autostart_enable_status_disable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    backend = DesktopEntryAutostart(tmp_path / "autostart", icon=Path("/i.png"))
    monkeypatch.setattr(cli, "_autostart_backend", lambda _os: backend)

    assert cli.main(["autostart", "status", "--json"]) == cli.EXIT_OK
    assert json.loads(capsys.readouterr().out)["enabled"] is False

    assert cli.main(["autostart", "enable"]) == cli.EXIT_OK
    assert "autostart enabled" in capsys.readouterr().out
    assert cli.main(["autostart", "status"]) == cli.EXIT_OK
    out = capsys.readouterr().out
    assert out.startswith("enabled") and "run --tray" in out

    assert cli.main(["autostart", "disable"]) == cli.EXIT_OK
    assert cli.main(["autostart", "disable"]) == cli.EXIT_OK
    assert "was already disabled" in capsys.readouterr().out
    assert not backend.status()


def test_cli_autostart_error_exit_codes(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class Failing:
        def enable(self, _c: Any) -> None:
            raise AutostartError("path too long")

        def disable(self) -> bool:
            raise PermissionError("denied")

    monkeypatch.setattr(cli, "_autostart_backend", lambda _os: Failing())
    assert cli.main(["autostart", "enable"]) == cli.EXIT_USAGE
    assert "path too long" in capsys.readouterr().err
    assert cli.main(["autostart", "disable"]) == cli.EXIT_UNAVAILABLE
