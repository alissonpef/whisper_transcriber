"""Regression: OS auto-skip uses only markers, not parametrization IDs."""

from __future__ import annotations

import sys

import pytest


@pytest.mark.parametrize("name", ["linux", "windows", "macos"])
def test_param_id_named_like_os_is_not_skipped(name: str) -> None:
    assert name in {"linux", "windows", "macos"}


@pytest.mark.linux
def test_linux_marker_only_runs_on_linux() -> None:
    assert sys.platform == "linux"


@pytest.mark.windows
def test_windows_marker_only_runs_on_windows() -> None:
    assert sys.platform == "win32"


@pytest.mark.macos
def test_macos_marker_only_runs_on_macos() -> None:
    assert sys.platform == "darwin"
