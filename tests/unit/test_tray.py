"""Unit tests for ``whisper_transcriber.ui.tray``."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

from whisper_transcriber.ui import tray


def test_import_pystray_handles_missing_module(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "pystray", None)
    assert tray._import_pystray() is None


def test_tray_start_missing_and_invalid_icon(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_pystray = SimpleNamespace(
        MenuItem=lambda *a, **kw: (a, kw),
        Menu=SimpleNamespace(SEPARATOR="---", __call__=lambda *a: a),
        Icon=lambda **kw: SimpleNamespace(run=lambda: None, stop=lambda: None, **kw),
    )
    monkeypatch.setattr(tray, "_import_pystray", lambda: (fake_pystray, Image))

    icon = tray.TrayIcon(on_toggle=lambda: None, on_quit=lambda: None)
    icon.start(tmp_path / "missing.png")
    assert icon.running is False

    bad_png = tmp_path / "bad.png"
    bad_png.write_bytes(b"not an image")
    icon.start(bad_png)
    assert icon.running is False


def test_tray_start_stop_and_safe_callbacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stopped: list[bool] = []

    class FakeIcon:
        HAS_NOTIFICATION = True

        def __init__(self, **_kw: Any) -> None:
            self.notified: list[tuple[str, str]] = []

        def run(self) -> None:
            pass

        def stop(self) -> None:
            stopped.append(True)

        def notify(self, body: str, title: str) -> None:
            self.notified.append((title, body))

    fake_pystray = SimpleNamespace(
        MenuItem=lambda *a, **kw: (a, kw),
        Menu=type("Menu", (), {"SEPARATOR": "---", "__init__": lambda self, *a: None}),
        Icon=FakeIcon,
    )
    monkeypatch.setattr(tray, "_import_pystray", lambda: (fake_pystray, Image))

    png = tmp_path / "icon.png"
    Image.new("RGB", (4, 4)).save(png)

    def boom() -> None:
        raise RuntimeError("cb boom")

    icon = tray.TrayIcon(
        on_toggle=boom,
        on_quit=boom,
        on_history=boom,
        on_incognito=lambda _on: boom(),
    )
    icon.start(png)
    assert icon.running is True
    icon.notify("Title", "Body")
    icon._handle_toggle()
    icon._handle_history()
    icon._handle_incognito()
    icon._handle_quit()
    assert icon.incognito is True
    icon.stop()
    assert icon.running is False and stopped == [True]
