"""macOS backends with mocked frameworks: run on any OS (RF-37, rule 5.6-9)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from tests.fakes import FakeRunner
from whisper_transcriber.config import Config
from whisper_transcriber.desktop.base import PasteError, PlatformInfo
from whisper_transcriber.desktop.factory import select_backends
from whisper_transcriber.desktop.macos.clipboard import (
    CONCEALED_TYPE,
    STRING_TYPE,
    TRANSIENT_TYPE,
    NSPasteboardClipboard,
)
from whisper_transcriber.desktop.macos.hotkeys import MacHotkeys
from whisper_transcriber.desktop.macos.notify import OsascriptNotifier, applescript_string
from whisper_transcriber.desktop.macos.paste import KEYCODE_V, CGEventPaste, OsascriptPaste
from whisper_transcriber.desktop.macos.permissions import (
    accessibility_trusted,
    microphone_ok,
)

MAC = PlatformInfo("macos", "arm64", "quartz", os_version="14.5")


class FakeQuartz:
    kCGEventFlagMaskCommand = 0x100000
    kCGEventFlagMaskControl = 0x040000
    kCGEventFlagMaskShift = 0x020000
    kCGEventFlagMaskAlternate = 0x080000
    kCGHIDEventTap = 0

    def __init__(self, *, null_event: bool = False, post_error: bool = False) -> None:
        self.events: list[dict[str, Any]] = []
        self.null_event = null_event
        self.post_error = post_error

    def CGEventCreateKeyboardEvent(self, source: Any, keycode: int, down: bool) -> Any:
        return None if self.null_event else {"keycode": keycode, "down": down, "flags": 0}

    def CGEventSetFlags(self, event: dict[str, Any], flags: int) -> None:
        event["flags"] = flags

    def CGEventPost(self, tap: int, event: dict[str, Any]) -> None:
        if self.post_error:
            raise RuntimeError("permission denied")
        self.events.append(event)


def test_cgevent_cmd_v_sequence() -> None:
    quartz = FakeQuartz()
    CGEventPaste(quartz=quartz).send("cmd+v")
    assert quartz.events == [
        {"keycode": KEYCODE_V, "down": True, "flags": FakeQuartz.kCGEventFlagMaskCommand},
        {"keycode": KEYCODE_V, "down": False, "flags": FakeQuartz.kCGEventFlagMaskCommand},
    ]
    assert KEYCODE_V == 9
    quartz = FakeQuartz()
    CGEventPaste(quartz=quartz).send("cmd+shift+v")  # terminal
    assert quartz.events[0]["flags"] == (
        FakeQuartz.kCGEventFlagMaskCommand | FakeQuartz.kCGEventFlagMaskShift
    )


def test_cgevent_errors_become_paste_errors() -> None:
    with pytest.raises(PasteError) as info:
        CGEventPaste(quartz=FakeQuartz(null_event=True)).send("cmd+v")
    assert info.value.code == "cgevent_failed"
    with pytest.raises(PasteError, match="permission denied"):
        CGEventPaste(quartz=FakeQuartz(post_error=True)).send("cmd+v")
    with pytest.raises(PasteError) as info:
        CGEventPaste(quartz=FakeQuartz()).send("cmd+c")
    assert info.value.code == "unsupported_combo"


def test_untrusted_falls_back_to_clipboard() -> None:
    assert CGEventPaste(quartz=FakeQuartz(), trusted=lambda: False).precheck() == (
        "accessibility_denied"
    )
    assert CGEventPaste(quartz=FakeQuartz(), trusted=lambda: True).precheck() is None
    assert CGEventPaste(quartz=FakeQuartz(), trusted=lambda: None).precheck() is None
    assert CGEventPaste(quartz=FakeQuartz()).precheck() is None

    # End-to-end: Injector copies, notifies, and does not send the keystroke.
    runner = FakeRunner()
    backends = select_backends(
        Config(),
        MAC,
        runner=runner,
        mac={"quartz": FakeQuartz(), "trusted": lambda: False, "appkit": FakeAppKit()},
    )
    assert backends.injector.method == "cgevent"
    result = backends.injector.inject("dictated text")
    assert (result.method, result.pasted, result.error) == (
        "clipboard_only",
        False,
        "accessibility_denied",
    )
    assert any("Accessibility denied" in note for note in backends.notes)


def test_osascript_paste_and_failures() -> None:
    runner = FakeRunner()
    OsascriptPaste(runner=runner).send("cmd+v")
    assert runner.calls[0][:2] == ["osascript", "-e"]
    assert runner.calls[0][2] == (
        'tell application "System Events" to keystroke "v" using {command down}'
    )
    runner = FakeRunner()
    OsascriptPaste(runner=runner).send("cmd+shift+v")
    assert "{shift down, command down}" in runner.calls[0][2]

    failing = FakeRunner(responses={"osascript": (1, "")})
    with pytest.raises(PasteError) as info:
        OsascriptPaste(runner=failing).send("cmd+v")
    assert info.value.code == "osascript_failed"

    def boom(*_a: Any, **_k: Any) -> Any:
        raise OSError("no osascript")

    with pytest.raises(PasteError):
        OsascriptPaste(runner=boom).send("cmd+v")


class FakeBoard:
    def __init__(self) -> None:
        self.data: dict[str, str] = {}
        self.cleared = 0

    def clearContents(self) -> None:
        self.cleared += 1
        self.data.clear()

    def setString_forType_(self, value: str, kind: str) -> bool:
        self.data[kind] = value
        return True

    def stringForType_(self, kind: str) -> str | None:
        return self.data.get(kind)


class FakeAppKit:
    def __init__(self) -> None:
        self.board = FakeBoard()
        self.NSPasteboard = SimpleNamespace(generalPasteboard=lambda: self.board)


def test_nspasteboard_unicode_roundtrip() -> None:
    appkit = FakeAppKit()
    clipboard = NSPasteboardClipboard(appkit=appkit)
    text = "action café — 日本語 🎙"
    assert clipboard.read() == ""
    assert clipboard.write(text) is True
    assert clipboard.read() == text
    assert appkit.board.data[STRING_TYPE] == text
    # tipos que escondem o ditado de gerenciadores de clipboard
    assert CONCEALED_TYPE in appkit.board.data and TRANSIENT_TYPE in appkit.board.data

    public = FakeAppKit()
    NSPasteboardClipboard(private=False, appkit=public).write("x")
    assert CONCEALED_TYPE not in public.board.data


def test_clipboard_falls_back_to_pbcopy(monkeypatch: pytest.MonkeyPatch) -> None:
    class BrokenAppKit:
        @property
        def NSPasteboard(self) -> Any:
            raise ImportError("no pyobjc")

    runner = FakeRunner(responses={"pbpaste": (0, "from pbpaste")})
    clipboard = NSPasteboardClipboard(appkit=BrokenAppKit(), runner=runner)
    assert clipboard.read() == "from pbpaste"
    assert clipboard.write("copied") is True
    assert runner.commands() == ["pbpaste", "pbcopy"]
    assert runner.inputs == [None, "copied"]


def test_notifier_escapes_applescript() -> None:
    assert applescript_string('says "hi"\n\\n') == '"says \\"hi\\" \\\\n"'
    runner = FakeRunner()
    assert OsascriptNotifier(runner=runner).notify('Title "x"', "line1\nline2") is True
    assert runner.calls[0][2] == 'display notification "line1 line2" with title "Title \\"x\\""'
    assert (
        OsascriptNotifier(runner=FakeRunner(responses={"osascript": (1, "")})).notify("a", "b")
        is False
    )

    def boom(*_a: Any, **_k: Any) -> Any:
        raise OSError

    assert OsascriptNotifier(runner=boom).notify("a", "b") is False


def test_accessibility_permission_sources() -> None:
    assert accessibility_trusted(listener=SimpleNamespace(IS_TRUSTED=True)) is True
    assert accessibility_trusted(listener=SimpleNamespace(IS_TRUSTED=False)) is False
    # Without IS_TRUSTED in pynput, falls back to AXIsProcessTrusted.
    fallback = SimpleNamespace(AXIsProcessTrusted=lambda: False)
    assert accessibility_trusted(listener=SimpleNamespace(), quartz=fallback) is False
    assert accessibility_trusted(listener=SimpleNamespace(), quartz=SimpleNamespace()) is None


def test_microphone_probe() -> None:
    class Stream:
        def __init__(self, **_k: Any) -> None:
            self.calls: list[str] = []

        def start(self) -> None: ...
        def stop(self) -> None: ...
        def close(self) -> None: ...

    assert microphone_ok(sd_module=SimpleNamespace(InputStream=Stream)) is True

    def denied(**_k: Any) -> Any:
        raise RuntimeError("Permission denied")

    assert microphone_ok(sd_module=SimpleNamespace(InputStream=denied)) is False

    def no_portaudio(**_k: Any) -> Any:
        raise OSError("PortAudio library not found")

    assert microphone_ok(sd_module=SimpleNamespace(InputStream=no_portaudio)) is None


def test_mac_hotkeys_report_missing_accessibility() -> None:
    started: list[dict[str, Any]] = []

    class Listener:
        daemon = False

        def __init__(self, mapping: dict[str, Any]) -> None:
            started.append(mapping)

        def start(self) -> None: ...
        def stop(self) -> None: ...

    keyboard = SimpleNamespace(GlobalHotKeys=Listener)
    bindings = {"dictate": "ctrl+shift+space", "ask": "ctrl+shift+alt+space"}

    denied = MacHotkeys(keyboard_module=keyboard, trusted=lambda: False)
    errors = denied.start(bindings, lambda _a: None)  # type: ignore[arg-type]
    assert len(errors) == 1 and "Privacy & Security -> Accessibility" in errors[0]
    assert "wt trigger" in errors[0] and len(started[0]) == 2  # Still registered the rest.

    granted = MacHotkeys(keyboard_module=keyboard, trusted=lambda: True)
    assert granted.start(bindings, lambda _a: None) == []  # type: ignore[arg-type]
    granted.stop()


def test_factory_macos_forced_choices() -> None:
    cfg = Config()
    cfg.desktop.macos.injector = "clipboard"
    cfg.desktop.macos.clipboard = "pbcopy"
    cfg.desktop.macos.hotkeys = "external"
    backends = select_backends(cfg, MAC, runner=FakeRunner(), mac={"trusted": lambda: True})
    assert backends.injector.method == "clipboard_only"
    assert backends.hotkeys.name == "external"
    assert type(backends.clipboard).__name__ == "PyperclipClipboard"
    assert type(backends.notifier).__name__ == "OsascriptNotifier"
