"""Tk popup: view only (T1.12). State and rules live in ``AppController``.

- RF-35: when opened via hotkey, appears as a ``-topmost`` overlay **without** ``focus_force()``.
- The global hotkey Tk binding only exists when there is no in-process hotkey backend
  (otherwise the same keypress would arrive twice, G8); the controller still debounces.
- Tk is not thread-safe: other threads use :class:`UiScheduler` (a queue drained by the
  Tk thread every 15 ms), never ``root.after`` directly.
"""

from __future__ import annotations

import contextlib
import importlib
import tkinter as tk
from collections.abc import Callable
from functools import partial
from typing import Any, Literal

from whisper_transcriber.logging_setup import get_logger
from whisper_transcriber.state import BUSY, RECORDING, AppState
from whisper_transcriber.ui.behaviors import StatusDotAnimator, fade_in
from whisper_transcriber.ui.components import (
    ActionButton,
    AudioWaveform,
    LoadingSpinner,
    StatusBar,
    TranscriptArea,
)
from whisper_transcriber.ui.history_window import HistoryWindow
from whisper_transcriber.ui.popup_support import (
    CANCELLABLE,
    KIND_COLORS,
    MAX_MODEL_LABEL_CHARS,
    POLL_MS,
    STATUS_MAP,
    STATUS_RESET_MS,
    Task,
    UiScheduler,
    enable_windows_dpi_awareness,
)
from whisper_transcriber.ui.popup_widgets import build_body, build_footer, build_header
from whisper_transcriber.ui.settings_window import SettingsWindow
from whisper_transcriber.ui.theme import Theme, apply_ttk_theme

log = get_logger("ui.popup")

WIDTH, HEIGHT, MIN_WIDTH, MIN_HEIGHT = 740, 460, 580, 320

__all__ = ["POLL_MS", "PopupWindow", "UiScheduler"]


class PopupWindow:
    """Implements ``AppView`` and ``PopupFocus``."""

    header: tk.Frame
    dot_canvas: tk.Canvas
    dot_animator: StatusDotAnimator
    title_label: tk.Label
    mode_btn: tk.Menubutton
    mode_menu: tk.Menu
    status_bar: StatusBar
    model_btn: tk.Menubutton
    model_menu: tk.Menu
    footer: tk.Frame
    waveform: AudioWaveform
    transcript: TranscriptArea
    toggle_btn: ActionButton
    rewrite_btn: ActionButton
    undo_btn: ActionButton
    copy_btn: ActionButton
    clear_btn: ActionButton
    loading: LoadingSpinner

    def _callback(
        self, name: Literal["on_close", "on_settings", "on_history", "on_rewrite", "on_undo"]
    ) -> Task:
        """Resolve the current action when invoked; controllers can replace actions later."""

        def invoke() -> None:
            getattr(self, name)()

        return invoke

    def __init__(
        self,
        *,
        title: str = "Whisper Transcriber",
        hotkey_label: str = "Ctrl+Shift+Space",
        tk_hotkey: str | None = None,
        always_on_top: bool = True,
    ) -> None:
        enable_windows_dpi_awareness()
        self.root = tk.Tk()
        self.root.title(title)
        self.root.configure(bg=Theme.BORDER_OUTER)
        self.root.minsize(MIN_WIDTH, MIN_HEIGHT)
        apply_ttk_theme(self.root)
        self.always_on_top = always_on_top
        if always_on_top:
            self.root.attributes("-topmost", True)
        self._center()
        self.root.overrideredirect(True)
        self.root.attributes("-alpha", 0.0)
        self.scheduler = UiScheduler(self.root)
        self._committed = ""
        self._status_job: str | None = None
        self._state = AppState.LOADING
        self._drag = (0, 0)
        self._record_mode = tk.StringVar(self.root, value="dictate")
        self._initialize_actions()
        self._build_layout(hotkey_label)
        self._bind_shortcuts(tk_hotkey)
        self.set_state(AppState.LOADING)
        self.root.after(0, fade_in, self.root, 0.0)

    def _initialize_actions(self) -> None:
        self.on_toggle: Callable[[str], None] = lambda _mode: None
        self.on_dictate_shortcut: Task = lambda: None
        self.on_rewrite: Task = lambda: None
        self.on_undo: Task = lambda: None
        self.on_copy: Callable[[str], bool] = lambda _text: False
        self.on_cancel: Task = lambda: None
        self.on_close: Task = lambda: None
        self.on_history: Task = lambda: None
        self.on_settings: Task = lambda: None
        self._settings_window: Any = None
        self._rewrite_menu_source: Callable[[], tuple[list[Any], str]] | None = None
        self._on_rewrite_model: Callable[[str], None] = lambda _id: None
        self._quota_source: Callable[[str], str] | None = None
        self._history_window: Any = None

    def _center(self) -> None:
        width, height = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        x, y = (width - WIDTH) // 2, (height - HEIGHT) // 2
        self.root.geometry(f"{WIDTH}x{HEIGHT}+{max(x, 0)}+{max(y, 0)}")

    def show_window(self, focus: bool = False) -> None:
        try:
            self.root.deiconify()
            self.root.lift()
            if self.always_on_top:
                self.root.attributes("-topmost", True)
            if focus:  # Only focus when explicitly requested.
                self.root.focus_force()
        except tk.TclError:
            log.debug("failed to show popup", exc_info=True)

    def hide(self) -> None:
        self.scheduler.call(self._withdraw)

    def _withdraw(self) -> None:
        with contextlib.suppress(tk.TclError):
            self.root.withdraw()

    def has_focus(self) -> bool:
        def check() -> bool:
            try:
                return self.root.focus_displayof() is not None and self.visible()
            except (tk.TclError, KeyError):
                return False

        try:
            return bool(self.scheduler.call(check))
        except TimeoutError:
            return False

    def visible(self) -> bool:
        try:
            return self.root.state() not in ("withdrawn", "iconic")
        except tk.TclError:
            return False

    def toggle_visibility(self) -> None:
        if self.visible():
            self._withdraw()
        else:
            self.show_window(focus=True)

    def run(self) -> None:
        self.root.mainloop()

    def destroy(self) -> None:
        self.scheduler.stop()
        with contextlib.suppress(Exception):
            self.dot_animator.stop()
        with contextlib.suppress(tk.TclError):
            self.root.quit()
            self.root.destroy()

    def set_state(self, state: AppState, detail: str = "") -> None:
        self._state = state
        text, color, dot = STATUS_MAP[state]
        self.status_bar.set_state(detail or text, color)
        self.dot_animator.set_state(dot)
        stoppable = state in CANCELLABLE
        busy = state in BUSY or state is AppState.LOADING
        self.toggle_btn.configure(
            text="Stop" if stoppable else "Record",
            state=tk.DISABLED if busy else tk.NORMAL,
        )
        self.toggle_btn.set_variant("danger" if stoppable else "primary")
        if state in RECORDING:
            self.waveform.start()
        else:
            self.waveform.stop()
        if state is AppState.LOADING:
            self.loading.show("Loading speech model")
        else:
            self.loading.hide()
        self.mode_btn.configure(
            state=tk.DISABLED if stoppable or state in BUSY else tk.NORMAL,
            bg=Theme.BTN_GHOST_BG,
            fg=Theme.BTN_GHOST_FG,
        )
        idle = state is AppState.IDLE
        for button in (self.rewrite_btn, self.clear_btn):
            button.configure(state=tk.NORMAL if idle else tk.DISABLED)

    def show_partial(self, text: str) -> None:
        joined = f"{self._committed} {text}".strip()
        self.transcript.set_text(joined)

    def append_final(self, text: str) -> None:
        self._committed = f"{self._committed} {text}".strip()
        self.transcript.set_text(self._committed)

    def set_text(self, text: str) -> None:
        self._committed = text
        self.transcript.set_text(text)

    def get_text(self) -> str:
        self._committed = self.transcript.get_text()
        return self._committed

    def set_rewrite_available(self, can_undo: bool) -> None:
        if can_undo:
            self.undo_btn.pack(side=tk.LEFT, padx=(0, 6), pady=10, after=self.rewrite_btn)
        else:
            self.undo_btn.pack_forget()

    def notify_status(self, text: str, kind: str = "info") -> None:
        self.status_bar.set_state(text, KIND_COLORS.get(kind, Theme.TEXT_SECONDARY))
        if self._status_job is not None:
            with contextlib.suppress(tk.TclError):
                self.root.after_cancel(self._status_job)
        self._status_job = self.root.after(STATUS_RESET_MS, self._restore_status)

    def _restore_status(self) -> None:
        self._status_job = None
        text, color, _dot = STATUS_MAP[self._state]
        self.status_bar.set_state(text, color)

    def show_history(self, store: Any, copy: Callable[[str], bool]) -> None:
        """Open (or bring to front) the history window (RF-25)."""
        window = self._history_window
        if window is not None and not window.closed:
            window.show()
            return
        self._history_window = HistoryWindow(self.root, store, copy)

    def set_rewrite_models(
        self, source: Callable[[], tuple[list[Any], str]], on_select: Callable[[str], None]
    ) -> None:
        """Connect the rewrite model selector. ``source`` returns (choices, current_id)."""
        self._rewrite_menu_source = source
        self._on_rewrite_model = on_select

    def set_quota_source(self, source: Callable[[str], str]) -> None:
        """Set the function that returns the quota summary per Gemini model."""
        self._quota_source = source

    def _fill_model_menu(self) -> None:
        menu = self.model_menu
        menu.delete(0, tk.END)
        if self._rewrite_menu_source is None:
            menu.add_command(label="Models unavailable", state=tk.DISABLED)
            return
        choices, current = self._rewrite_menu_source()
        locals_list = [c for c in choices if c.kind == "local"]
        cloud_list = [c for c in choices if c.kind == "gemini"]

        if locals_list:
            menu.add_command(label="Local models", state=tk.DISABLED)
            for choice in locals_list:
                self._add_model_item(menu, choice, current)

        if cloud_list:
            if locals_list:
                menu.add_separator()
            menu.add_command(label="Gemini / Gemma (cloud)", state=tk.DISABLED)
            for choice in cloud_list:
                self._add_model_item(menu, choice, current)

        menu.add_separator()
        menu.add_command(label="Settings & quotas…", command=self._callback("on_settings"))

    def _add_model_item(self, menu: tk.Menu, choice: Any, current: str) -> None:
        mark = "●" if choice.id == current else " "
        label = f"{mark}  {choice.label}"
        if not choice.available:
            label += "  (unavailable)"
        elif choice.kind == "gemini" and self._quota_source is not None:
            badge = self._quota_source(choice.gemini_model)
            if badge:
                label += f"  [{badge}]"
        menu.add_command(
            label=label,
            state=tk.NORMAL if choice.available else tk.DISABLED,
            command=partial(self._on_rewrite_model, choice.id),
        )

    def show_settings(self, **kwargs: Any) -> None:
        """Open (or bring to front) the settings window."""
        window = self._settings_window
        if window is not None and not window.closed:
            window.show()
            return
        self._settings_window = SettingsWindow(self.root, **kwargs)

    def set_rewrite_model_label(self, text: str) -> None:
        clean = text.strip()
        if len(clean) > MAX_MODEL_LABEL_CHARS:
            clean = clean[: MAX_MODEL_LABEL_CHARS - 1] + "…"
        self.model_btn.config(text=f"{clean} ▾" if clean else "No model ▾")

    def ask_yes_no(self, title: str, message: str) -> bool:
        """Modal dialog (Tk thread). Used by ``cloud_clipboard = "confirm"``."""
        messagebox = importlib.import_module("tkinter")

        self.show_window(focus=True)
        return bool(messagebox.askyesno(title, message, parent=self.root))

    def set_meta(self, text: str) -> None:
        self.status_bar.set_meta(text)

    def set_level(self, rms: float) -> None:
        self.waveform.set_level(rms)  # Writes a float only; safe outside the Tk thread.

    def _build_layout(self, hotkey_label: str) -> None:
        self._shell = tk.Frame(self.root, bg=Theme.BG_PRIMARY, highlightthickness=0)
        self._shell.pack(fill=tk.BOTH, expand=True, padx=1, pady=1)
        build_header(self)
        build_body(self)
        build_footer(self, hotkey_label)

    def _bind_shortcuts(self, tk_hotkey: str | None) -> None:
        self.root.bind("<Escape>", lambda _e: self._escape())
        self.root.bind("<Control-Shift-C>", lambda _e: self._copy_all())
        self.root.bind("<Control-Shift-L>", lambda _e: self._clear())
        self.root.bind("<Control-h>", lambda _e: self.on_history())
        if tk_hotkey:  # Only when there is no in-process hotkey backend (G8).
            self.root.bind(tk_hotkey, lambda _e: self.on_dictate_shortcut())

    def _escape(self) -> None:
        if self._state in CANCELLABLE:  # Active recording or answer (RF-21).
            self.on_cancel()
        else:
            self._withdraw()

    def _copy_all(self) -> None:
        text = self.get_text()
        if not text:
            return
        if self.on_copy(text):
            self.notify_status("Copied to clipboard", "success")
        else:
            self.notify_status("Copy failed", "error")

    def _clear(self) -> None:
        self.set_text("")
        self.set_rewrite_available(False)
        self.notify_status("Text cleared", "info")

    def _drag_start(self, event: tk.Event[tk.Misc]) -> None:
        self._drag = (event.x, event.y)

    def _drag_motion(self, event: tk.Event[tk.Misc]) -> None:
        with contextlib.suppress(tk.TclError):
            x = self.root.winfo_x() + event.x - self._drag[0]
            y = self.root.winfo_y() + event.y - self._drag[1]
            self.root.geometry(f"+{x}+{y}")
