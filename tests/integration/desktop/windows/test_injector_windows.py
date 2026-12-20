"""[W] SendInput: INPUT size, Ctrl+V sequence, modifiers, and elevated target."""

from __future__ import annotations

import ctypes
import struct

import pytest

from tests.fakes import FakeClipboard, FakeWin32
from whisper_transcriber.desktop.base import PasteError
from whisper_transcriber.desktop.injector import Injector, InjectorOptions
from whisper_transcriber.desktop.windows import _win32
from whisper_transcriber.desktop.windows.paste import SendInputPaste

pytestmark = pytest.mark.windows

VK_CONTROL, VK_SHIFT, VK_MENU, VK_V = 0x11, 0x10, 0x12, 0x56
DOWN, UP = 0, 2


def test_input_struct_size_x64() -> None:

    expected = 40 if struct.calcsize("P") == 8 else 28
    assert ctypes.sizeof(_win32.INPUT) == expected
    assert ctypes.sizeof(_win32.KEYBDINPUT) == (24 if expected == 40 else 16)


def test_sendinput_sequence_ctrl_v() -> None:

    fake = FakeWin32()
    SendInputPaste(user32=fake).send("ctrl+v")
    assert len(fake.send_input_calls) == 1  # Single SendInput call.
    count, events, size = fake.send_input_calls[0]
    assert count == 4
    assert events == [(VK_CONTROL, DOWN), (VK_V, DOWN), (VK_V, UP), (VK_CONTROL, UP)]
    assert size == ctypes.sizeof(
        __import__("whisper_transcriber.desktop.windows._win32", fromlist=["INPUT"]).INPUT
    )


def test_sendinput_blocked_is_reported() -> None:

    with pytest.raises(PasteError) as info:
        SendInputPaste(user32=FakeWin32(sendinput_result=0)).send("ctrl+v")
    assert info.value.code == "sendinput_blocked"


def test_releases_held_modifiers_first() -> None:

    fake = FakeWin32(held_keys=[VK_SHIFT, VK_MENU])  # User is still holding Ctrl+Shift+Alt.
    SendInputPaste(user32=fake).send("ctrl+v")
    assert len(fake.send_input_calls) == 2
    _n, release, _s = fake.send_input_calls[0]
    assert release == [(VK_SHIFT, UP), (VK_MENU, UP)]
    _n, paste, _s = fake.send_input_calls[1]
    assert paste == [(VK_CONTROL, DOWN), (VK_V, DOWN), (VK_V, UP), (VK_CONTROL, UP)]


def test_elevated_target_falls_back_to_clipboard() -> None:

    fake = FakeWin32()
    notes: list[tuple[str, str]] = []
    notifier = type("N", (), {"notify": lambda self, t, b: notes.append((t, b)) or True})()
    clipboard = FakeClipboard("before")
    paste = SendInputPaste(user32=fake, target_elevated=lambda: True)
    result = Injector(
        clipboard, paste, notifier, options=InjectorOptions(sleep=lambda s: None)
    ).inject("text")
    assert (result.method, result.pasted, result.error) == (
        "clipboard_only",
        False,
        "elevated_target",
    )
    assert fake.send_input_calls == []  # No SendInput (would fail silently).
    assert clipboard.text == "text"  # Text remains available for manual paste.
    assert "administrator" in notes[0][1]

    # When our own process is elevated too, UIPI does not block pasting.
    paste = SendInputPaste(user32=fake, self_elevated=True, target_elevated=lambda: True)
    assert (
        Injector(FakeClipboard(), paste, notifier, options=InjectorOptions(sleep=lambda s: None))
        .inject("x")
        .pasted
    )


def test_remember_target_records_foreground() -> None:

    paste = SendInputPaste(user32=FakeWin32(foreground=0xABCD))
    paste.remember_target()
    assert paste.target_hwnd == 0xABCD


def test_real_elevation_check_of_own_window_does_not_crash() -> None:

    assert _win32.process_elevated(__import__("os").getpid()) in (True, False, None)
