"""Tray (RF-25, RF-26, RF-41): logic without creating a real icon."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from whisper_transcriber.ui.tray import TrayIcon, tray_supported


class FakeMenuItem:
    def __init__(self, text: str, action: Any = None, **kw: Any) -> None:
        self.text, self.action, self.kw = text, action, kw


def fake_pystray() -> Any:
    return SimpleNamespace(MenuItem=FakeMenuItem, Menu=SimpleNamespace(SEPARATOR="---"))


def test_tray_disabled_on_macos() -> None:
    assert tray_supported("linux") and tray_supported("windows")
    assert not tray_supported("macos")  # RF-41: pystray exige a main thread do Tk


def test_menu_has_history_and_incognito() -> None:
    tray = TrayIcon(
        lambda: None, lambda: None, on_history=lambda: None, on_incognito=lambda _b: None
    )
    items = tray.build_menu_items(fake_pystray())
    texts = [i if isinstance(i, str) else i.text for i in items]
    assert texts == [
        "Show / Hide",
        "History",
        "Incognito (do not save history)",
        "---",
        "Quit",
    ]
    incognito = items[2]
    assert incognito.kw["checked"](incognito) is False


def test_menu_without_optional_entries() -> None:
    items = TrayIcon(lambda: None, lambda: None).build_menu_items(fake_pystray())
    assert [i if isinstance(i, str) else i.text for i in items] == [
        "Show / Hide",
        "---",
        "Quit",
    ]


def test_incognito_toggle_and_callbacks_are_isolated() -> None:
    states: list[bool] = []
    calls: list[str] = []
    tray = TrayIcon(
        lambda: calls.append("toggle"),
        lambda: (_ for _ in ()).throw(RuntimeError("quit failed")),  # Must not kill the thread.
        on_history=lambda: calls.append("history"),
        on_incognito=states.append,
    )
    tray._handle_incognito()
    tray._handle_incognito()
    assert states == [True, False] and tray.incognito is False
    tray._handle_toggle()
    tray._handle_history()
    tray._handle_quit()  # Callback exception is logged, not propagated.
    assert calls == ["toggle", "history"]


def test_notify_requires_running_icon() -> None:
    tray = TrayIcon(lambda: None, lambda: None)
    assert not tray.running
    try:
        tray.notify("t", "b")
    except RuntimeError:
        pass
    else:
        raise AssertionError("expected RuntimeError without icon")
    tray._icon = SimpleNamespace(HAS_NOTIFICATION=True, notify=lambda body, title: None)
    tray.notify("t", "b")
    tray.stop()
    assert not tray.running
