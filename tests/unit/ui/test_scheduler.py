"""``UiScheduler``: the queue keeps draining while a task opens a modal dialog."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from whisper_transcriber.ui.popup_window import PopupWindow, UiScheduler


class FakeRoot:
    """``after`` stores the next call; ``fire`` executes it (as the Tk loop would)."""

    def __init__(self) -> None:
        self.pending: list[Callable[[], Any]] = []

    def after(self, _ms: int, fn: Callable[[], Any]) -> None:
        self.pending.append(fn)

    def fire(self) -> None:
        self.pending.pop(0)()


def test_drain_reschedules_before_running_tasks() -> None:
    """Regression: the clipboard confirmation modal dialog froze the queue (RF-21)."""
    root = FakeRoot()
    scheduler = UiScheduler(root)  # type: ignore[arg-type]
    seen: list[str] = []

    def open_modal_dialog() -> None:
        scheduler(lambda: seen.append("esc"))  # Escape is pressed while the dialog is open.
        root.fire()  # The dialog's nested loop runs the next drain.
        seen.append("dialog closed")

    scheduler(open_modal_dialog)
    root.fire()  # The first drain opens the dialog.
    assert seen == ["esc", "dialog closed"]
    assert len(root.pending) == 1


def test_popup_callback_uses_latest_action() -> None:
    popup = PopupWindow.__new__(PopupWindow)
    seen: list[str] = []
    popup.on_settings = lambda: seen.append("first")
    callback = popup._callback("on_settings")
    popup.on_settings = lambda: seen.append("updated")

    callback()

    assert seen == ["updated"]
