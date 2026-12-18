"""[M] Clipboard with the runner's real ``NSPasteboard``."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from whisper_transcriber.desktop.macos.clipboard import NSPasteboardClipboard

pytestmark = pytest.mark.macos


@pytest.fixture
def restore_pasteboard() -> Iterator[NSPasteboardClipboard]:
    clipboard = NSPasteboardClipboard()
    saved = clipboard.read()
    yield clipboard
    clipboard.write(saved)


def test_nspasteboard_unicode_roundtrip(restore_pasteboard: NSPasteboardClipboard) -> None:
    text = "ação café — 日本語 🎙"
    assert restore_pasteboard.write(text) is True
    assert restore_pasteboard.read() == text
