"""[W] Autostart with the real registry, in a test key (removed in teardown)."""

from __future__ import annotations

import contextlib
import importlib
from collections.abc import Iterator

import pytest

from whisper_transcriber.desktop.windows.autostart import MAX_COMMAND_CHARS, RunKeyAutostart

pytestmark = pytest.mark.windows

TEST_KEY = r"Software\whisper-transcriber-test"


@pytest.fixture
def run_key() -> Iterator[RunKeyAutostart]:
    winreg = importlib.import_module("winreg")

    backend = RunKeyAutostart(key_path=TEST_KEY, value_name="whisper-transcriber-test")
    yield backend
    with contextlib.suppress(FileNotFoundError):
        winreg.DeleteKey(winreg.HKEY_CURRENT_USER, TEST_KEY)


def test_run_key_roundtrip(run_key: RunKeyAutostart) -> None:
    command = [r"C:\Program Files\wt app\.venv\Scripts\wtw.exe", "run", "--tray"]
    assert not run_key.status()
    line = run_key.enable(command)
    assert line == r'"C:\Program Files\wt app\.venv\Scripts\wtw.exe" run --tray'
    assert len(line) <= MAX_COMMAND_CHARS
    assert run_key.status() and run_key.registered_command() == line
    assert run_key.disable() is True
    assert not run_key.status() and run_key.disable() is False
