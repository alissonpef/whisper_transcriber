"""[W] Real Win32 clipboard (user's previous contents are restored at the end)."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from whisper_transcriber.desktop.windows import _win32
from whisper_transcriber.desktop.windows.clipboard import EXCLUDE_FORMAT, Win32Clipboard

pytestmark = pytest.mark.windows

PTBR = 'ação, memória, ü — çÇ ãõ 🚀 "aspas"\nlinha 2'


@pytest.fixture
def clipboard() -> Iterator[object]:

    board = Win32Clipboard(private=False)
    previous = board.read()
    yield board
    if previous:
        board.write(previous)


def test_unicode_roundtrip_ptbr(clipboard) -> None:  # type: ignore[no-untyped-def]
    assert clipboard.write(PTBR)
    assert clipboard.read() == PTBR
    assert clipboard.write("")
    assert clipboard.read() == ""


def test_sets_exclude_from_history_format(clipboard) -> None:  # type: ignore[no-untyped-def]

    user32 = _win32.user32()
    fmt = user32.RegisterClipboardFormatW(EXCLUDE_FORMAT)
    assert Win32Clipboard(private=True).write("private dictation")
    assert user32.IsClipboardFormatAvailable(fmt)
    assert Win32Clipboard().read() == "private dictation"

    assert Win32Clipboard(private=False).write("normal copy")
    assert not user32.IsClipboardFormatAvailable(fmt)


def test_open_clipboard_retries_when_busy() -> None:

    class BusyUser32:
        calls = 0

        def OpenClipboard(self, hwnd: object) -> bool:
            BusyUser32.calls += 1
            return False

    sleeps: list[float] = []
    board = Win32Clipboard(user32=BusyUser32(), sleep=sleeps.append)
    assert board.read() == ""
    assert BusyUser32.calls == 5 and sleeps == [0.02] * 4
