"""Unit tests for portable desktop fallback adapters."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Any

import pytest

from whisper_transcriber.desktop.base import PasteError
from whisper_transcriber.desktop.clipboard import PyperclipClipboard
from whisper_transcriber.desktop.hotkeys import ExternalHotkeys, PynputHotkeys
from whisper_transcriber.desktop.paste import PynputPaste


def test_pyperclip_clipboard_read_write_and_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    store = {"text": "hello"}
    fake_pyperclip = SimpleNamespace(
        paste=lambda: store["text"],
        copy=lambda value: store.__setitem__("text", value),
    )
    monkeypatch.setitem(sys.modules, "pyperclip", fake_pyperclip)
    cb = PyperclipClipboard()
    assert cb.read() == "hello"
    assert cb.write("world") is True
    assert store["text"] == "world"

    def boom(*_a: Any) -> Any:
        raise RuntimeError("clipboard locked")

    monkeypatch.setitem(sys.modules, "pyperclip", SimpleNamespace(paste=boom, copy=boom))
    assert cb.read() == ""
    assert cb.write("fail") is False


def test_pynput_paste_send_and_errors() -> None:
    events: list[tuple[str, Any]] = []

    class FakeController:
        def press(self, k: Any) -> None:
            if k == "x":
                raise RuntimeError("send failed")
            events.append(("press", k))

        def release(self, k: Any) -> None:
            events.append(("release", k))

    fake_kb = SimpleNamespace(
        Key=SimpleNamespace(ctrl="CTRL", shift="SHIFT", alt="ALT", cmd="CMD"),
        Controller=FakeController,
    )
    paste = PynputPaste(keyboard_module=fake_kb)
    assert paste.available() is True
    paste.send("ctrl+shift+v")
    assert events == [
        ("press", "CTRL"),
        ("press", "SHIFT"),
        ("press", "v"),
        ("release", "v"),
        ("release", "SHIFT"),
        ("release", "CTRL"),
    ]

    with pytest.raises(PasteError, match="pynput_failed"):
        paste.send("ctrl+x")

    # available() returns False if pynput import fails.
    bad = PynputPaste()
    bad._module = lambda: (_ for _ in ()).throw(ImportError("no pynput"))  # type: ignore[method-assign]
    assert bad.available() is False


def test_external_and_pynput_hotkeys() -> None:
    ext = ExternalHotkeys()
    assert ext.start({"dictate": "ctrl+alt+space"}, lambda _a: None) == []
    ext.stop()

    started: list[Any] = []
    stopped: list[bool] = []

    class FakeListener:
        def __init__(self, mapping: dict[str, Any]) -> None:
            self.mapping = mapping
            self.daemon = False

        def start(self) -> None:
            started.append(self)

        def stop(self) -> None:
            stopped.append(True)

    fake_kb = SimpleNamespace(GlobalHotKeys=FakeListener)
    hk = PynputHotkeys(os_name="linux", keyboard_module=fake_kb)
    seen: list[str] = []
    errors = hk.start({"dictate": "ctrl+alt+space", "ask": "", "cancel": "bad+"}, seen.append)
    assert len(errors) == 1 and "hotkeys.cancel" in errors[0]
    assert len(started) == 1 and started[0].daemon is True
    next(iter(started[0].mapping.values()))()
    assert seen == ["dictate"]
    hk.stop()
    assert stopped == [True]

    # Empty mapping returns without starting listener.
    assert hk.start({"dictate": ""}, seen.append) == []

    # Listener creation error is captured as error message.
    bad_kb = SimpleNamespace(GlobalHotKeys=lambda _m: (_ for _ in ()).throw(RuntimeError("x11")))
    hk_err = PynputHotkeys(os_name="linux", keyboard_module=bad_kb)
    errs = hk_err.start({"dictate": "ctrl+alt+space"}, seen.append)
    assert errs == ["pynput unavailable: x11"]
