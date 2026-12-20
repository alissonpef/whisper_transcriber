"""Constants, Tk helper primitives, and thread-safe scheduler for the popup window."""

from __future__ import annotations

import contextlib
import ctypes
import queue
import sys
import threading
import tkinter as tk
from collections.abc import Callable
from typing import Any

from whisper_transcriber.logging_setup import get_logger, redacted_exception
from whisper_transcriber.state import RECORDING, AppState
from whisper_transcriber.ui.theme import Theme

log = get_logger("ui.popup")

POLL_MS = 15
STATUS_RESET_MS = 2800
MAX_MODEL_LABEL_CHARS = 24

Task = Callable[[], None]

STATUS_MAP = {
    AppState.LOADING: ("Loading model...", Theme.COLOR_PROCESSING, "LOADING"),
    AppState.IDLE: ("Ready", Theme.TEXT_SECONDARY, "IDLE"),
    AppState.RECORDING_DICTATE: ("Recording dictation...", Theme.COLOR_RECORDING, "RECORDING"),
    AppState.RECORDING_ASK: ("Recording question...", Theme.COLOR_RECORDING, "RECORDING"),
    AppState.FINALIZING: ("Transcribing...", Theme.COLOR_PROCESSING, "PROCESSING"),
    AppState.OUTPUT: ("Pasting text...", Theme.COLOR_PROCESSING, "PROCESSING"),
    AppState.THINKING: ("Processing answer...", Theme.COLOR_PROCESSING, "PROCESSING"),
    AppState.SPEAKING: ("Speaking answer...", Theme.COLOR_SUCCESS, "SPEAKING"),
    AppState.ERROR: ("Error loading model", Theme.COLOR_RECORDING, "IDLE"),
}
KIND_COLORS = {
    "success": Theme.COLOR_SUCCESS,
    "error": Theme.COLOR_RECORDING,
    "processing": Theme.COLOR_PROCESSING,
    "info": Theme.TEXT_SECONDARY,
}
CANCELLABLE = RECORDING | {AppState.THINKING, AppState.SPEAKING}
RECORD_MODES = {"dictate": "Dictate", "ask": "Ask", "ask-clipboard": "Ask + clipboard"}


def enable_windows_dpi_awareness() -> None:
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (OSError, AttributeError):
        with contextlib.suppress(Exception):
            ctypes.windll.user32.SetProcessDPIAware()


def bind_hover(
    widget: tk.Widget,
    *,
    normal_bg: str,
    hover_bg: str,
    normal_fg: str,
    hover_fg: str,
) -> None:
    def on_enter(_e: tk.Event[tk.Misc]) -> None:
        if str(widget.cget("state")) == tk.DISABLED:
            return
        opts: dict[str, Any] = {"bg": hover_bg, "fg": hover_fg}
        widget.configure(**opts)

    def on_leave(_e: tk.Event[tk.Misc]) -> None:
        if str(widget.cget("state")) == tk.DISABLED:
            return
        opts: dict[str, Any] = {"bg": normal_bg, "fg": normal_fg}
        widget.configure(**opts)

    widget.bind("<Enter>", on_enter)
    widget.bind("<Leave>", on_leave)


def selector_menu(button: tk.Menubutton, *, postcommand: Task | None = None) -> tk.Menu:
    menu = tk.Menu(
        button,
        tearoff=0,
        bg=Theme.BG_HEADER,
        fg=Theme.TEXT_PRIMARY,
        activebackground=Theme.ACCENT,
        activeforeground=Theme.ACCENT_ON,
        disabledforeground=Theme.TEXT_MUTED,
        font=Theme.FONT_LABEL,
        bd=1,
        relief=tk.SOLID,
        postcommand=postcommand or "",
    )
    button.configure(menu=menu)
    return menu


class UiScheduler:
    """Executes tasks on the Tk thread; safe to call from any thread."""

    def __init__(self, root: tk.Misc) -> None:
        self.root = root
        self._queue: queue.SimpleQueue[Task] = queue.SimpleQueue()
        self._main = threading.get_ident()
        self._running = True
        self.root.after(POLL_MS, self._drain)

    def __call__(self, task: Task) -> None:
        self._queue.put(task)

    def _drain(self) -> None:
        if not self._running:
            return
        # Reschedule BEFORE running tasks: a task may open a modal dialog (e.g. cloud
        # clipboard consent) whose nested loop must keep draining Esc/cancel triggers (RF-21).
        with contextlib.suppress(tk.TclError):
            self.root.after(POLL_MS, self._drain)
        while True:
            try:
                task = self._queue.get_nowait()
            except queue.Empty:
                break
            try:
                task()
            except Exception:
                log.exception("UI task failed")

    def call(self, fn: Callable[[], Any], timeout_s: float = 1.0) -> Any:
        """Run ``fn`` on the Tk thread and wait for the result (for other threads)."""
        if threading.get_ident() == self._main:
            return fn()
        done = threading.Event()
        box: dict[str, Any] = {}

        def task() -> None:
            try:
                box["value"] = fn()
            except Exception as exc:  # Keep UI task dispatch failures inside this boundary.
                log.debug(
                    "Ui task dispatch failed (%s)",
                    type(exc).__name__,
                    exc_info=redacted_exception(exc),
                )
                box["error"] = exc
            finally:
                done.set()

        self(task)
        if not done.wait(timeout_s):
            raise TimeoutError("UI did not respond")
        if "error" in box:
            raise box["error"]
        return box.get("value")

    def stop(self) -> None:
        self._running = False
