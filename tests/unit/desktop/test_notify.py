"""Desktop notifications (RF-28): never raise exceptions."""

from __future__ import annotations

import subprocess
from typing import Any

import pytest

from tests.fakes import FakeRunner
from whisper_transcriber.desktop.linux.notify import NotifySend
from whisper_transcriber.desktop.notify import (
    CallbackNotifier,
    LogNotifier,
)


def test_notifier_never_raises() -> None:
    def boom(*_a: Any, **_k: Any) -> Any:
        raise OSError("no dbus")

    def timeout(*_a: Any, **_k: Any) -> Any:
        raise subprocess.TimeoutExpired("notify-send", 1)

    notifiers = [
        LogNotifier(),
        CallbackNotifier(),  # No tray attached.
        NotifySend(runner=boom, which=lambda _n: "/usr/bin/notify-send"),
        NotifySend(runner=timeout, which=lambda _n: "/usr/bin/notify-send"),
        NotifySend(runner=boom, which=lambda _n: None),  # Tool unavailable.
    ]
    failing = CallbackNotifier()
    failing.attach(lambda _t, _b: (_ for _ in ()).throw(RuntimeError("tray died")))
    notifiers.append(failing)
    for notifier in notifiers:
        assert notifier.notify("Title", "Body") is False


def test_notify_send_command_and_result() -> None:
    runner = FakeRunner()
    notifier = NotifySend(runner=runner, which=lambda _n: "/usr/bin/notify-send")
    assert notifier.notify("Hotkey unavailable", "busy") is True
    assert runner.commands()[0].startswith("notify-send --app-name=whisper-transcriber")
    assert runner.commands()[0].endswith("Hotkey unavailable busy")


def test_callback_notifier_delivers_after_attach() -> None:
    received: list[tuple[str, str]] = []
    notifier = CallbackNotifier()
    assert notifier.notify("a", "b") is False  # Before tray attaches: log only.
    notifier.attach(lambda title, body: received.append((title, body)))
    assert notifier.notify("GPU unavailable", "CPU") is True
    assert received == [("GPU unavailable", "CPU")]
    notifier.attach(None)
    assert notifier.notify("a", "b") is False


@pytest.mark.parametrize("text", ["", "action with café", "x" * 5000])
def test_notify_accepts_any_text(text: str) -> None:
    assert LogNotifier().notify(text, text) is False
