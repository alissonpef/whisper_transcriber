"""[M] Paste with CGEvent: real ``Quartz`` imported, ``CGEventPost`` mocked."""

from __future__ import annotations

from typing import Any

import pytest

from whisper_transcriber.desktop.macos.paste import KEYCODE_V, CGEventPaste

pytestmark = pytest.mark.macos


def test_cgevent_cmd_v_sequence(monkeypatch: pytest.MonkeyPatch) -> None:
    Quartz = pytest.importorskip("Quartz")
    posted: list[Any] = []
    monkeypatch.setattr(Quartz, "CGEventPost", lambda tap, event: posted.append((tap, event)))

    CGEventPaste().send("cmd+v")

    assert len(posted) == 2  # key down + key up
    for (tap, event), down in zip(posted, (True, False), strict=True):
        assert tap == Quartz.kCGHIDEventTap
        assert (
            Quartz.CGEventGetIntegerValueField(event, Quartz.kCGKeyboardEventKeycode) == KEYCODE_V
        )
        assert Quartz.CGEventGetFlags(event) & Quartz.kCGEventFlagMaskCommand
        assert (Quartz.CGEventGetType(event) == Quartz.kCGEventKeyDown) is down


def test_untrusted_falls_back_to_clipboard() -> None:
    paste = CGEventPaste(trusted=lambda: False)
    assert paste.precheck() == "accessibility_denied"
