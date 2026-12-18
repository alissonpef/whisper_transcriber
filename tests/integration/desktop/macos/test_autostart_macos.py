"""[M] LaunchAgent: valid plist in a temporary HOME."""

from __future__ import annotations

import plistlib
from pathlib import Path

import pytest

from whisper_transcriber.desktop.macos.autostart import LABEL, LaunchAgentAutostart

pytestmark = pytest.mark.macos


def test_launchagent_plist_valid(tmp_path: Path) -> None:
    backend = LaunchAgentAutostart(tmp_path / "Library" / "LaunchAgents")
    command = ["/Users/u/wt/.venv/bin/wt", "run", "--tray"]
    path = backend.enable(command)
    data = plistlib.loads(path.read_bytes())
    assert data["Label"] == LABEL and data["RunAtLoad"] is True
    assert data["ProgramArguments"] == command
    assert backend.status() and backend.disable() is True
