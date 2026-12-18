"""Tk popup: view only (T1.12). State and rules live in ``AppController``.

- RF-35: when opened via hotkey, appears as a ``-topmost`` overlay **without** ``focus_force()``.
- The global hotkey Tk binding only exists when there is no in-process hotkey backend
  (otherwise the same keypress would arrive twice, G8); the controller still debounces.
- Tk is not thread-safe: other threads use :class:`UiScheduler` (a queue drained by the
  Tk thread every 15 ms), never ``root.after`` directly.
"""

from __future__ import annotations

import contextlib
import ctypes
import importlib
import queue
import sys
import threading
import tkinter as tk
from collections.abc import Callable
from functools import partial
from typing import Any, Literal

from whisper_transcriber.logging_setup import get_logger, redacted_exception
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
from whisper_transcriber.ui.settings_window import SettingsWindow
from whisper_transcriber.ui.theme import Theme, apply_ttk_theme

log = get_logger("ui.popup")

WIDTH, HEIGHT, MIN_WIDTH, MIN_HEIGHT = 740, 460, 580, 320
POLL_MS = 15
STATUS_RESET_MS = 2800
MAX_MODEL_LABEL_CHARS = 24

Task = Callable[[], None]

_STATUS = {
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
_KIND_COLORS = {
    "success": Theme.COLOR_SUCCESS,
    "error": Theme.COLOR_RECORDING,
    "processing": Theme.COLOR_PROCESSING,
    "info": Theme.TEXT_SECONDARY,
}


_CANCELLABLE = RECORDING | {AppState.THINKING, AppState.SPEAKING}
_RECORD_MODES = {"dictate": "Dictate", "ask": "Ask", "ask-clipboard": "Ask + clipboard"}


def _enable_windows_dpi_awareness() -> None:
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (OSError, AttributeError):
        with contextlib.suppress(Exception):
            ctypes.windll.user32.SetProcessDPIAware()


def _bind_hover(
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


def _selector_menu(button: tk.Menubutton, *, postcommand: Task | None = None) -> tk.Menu:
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
        # Reagenda ANTES de rodar as tarefas: uma tarefa pode abrir um diálogo modal (ex.:
        # confirmar o envio do clipboard à nuvem), cujo laço aninhado precisa continuar
        # drenando a fila (Esc/atalhos de cancelar, RF-21) enquanto o diálogo está aberto.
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


class PopupWindow:
    """Implements ``AppView`` and ``PopupFocus``."""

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
        _enable_windows_dpi_awareness()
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
        text, color, dot = _STATUS[state]
        self.status_bar.set_state(detail or text, color)
        self.dot_animator.set_state(dot)
        stoppable = state in _CANCELLABLE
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
        self.status_bar.set_state(text, _KIND_COLORS.get(kind, Theme.TEXT_SECONDARY))
        if self._status_job is not None:
            with contextlib.suppress(tk.TclError):
                self.root.after_cancel(self._status_job)
        self._status_job = self.root.after(STATUS_RESET_MS, self._restore_status)

    def _restore_status(self) -> None:
        self._status_job = None
        text, color, _dot = _STATUS[self._state]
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
        self.waveform.set_level(rms)  # só grava um float; seguro fora da thread do Tk

    def _build_layout(self, hotkey_label: str) -> None:
        self._shell = tk.Frame(self.root, bg=Theme.BG_PRIMARY, highlightthickness=0)
        self._shell.pack(fill=tk.BOTH, expand=True, padx=1, pady=1)
        self._build_header()
        self._build_body()
        self._build_footer(hotkey_label)

    def _build_header(self) -> None:
        self.header = tk.Frame(self._shell, bg=Theme.BG_HEADER, height=44, highlightthickness=0)
        self.header.pack(fill=tk.X)
        self.header.pack_propagate(False)

        self.dot_canvas = tk.Canvas(
            self.header, width=16, height=16, bg=Theme.BG_HEADER, highlightthickness=0
        )
        self.dot_canvas.pack(side=tk.LEFT, padx=(14, 8))
        ring_id = self.dot_canvas.create_oval(1, 1, 15, 15, outline=Theme.BG_HEADER, width=1)
        dot_id = self.dot_canvas.create_oval(4, 4, 12, 12, fill=Theme.COLOR_IDLE, outline="")
        self.dot_animator = StatusDotAnimator(self.root, self.dot_canvas, dot_id, ring_id)

        self.title_label = tk.Label(
            self.header,
            text="Whisper Transcriber",
            bg=Theme.BG_HEADER,
            fg=Theme.TEXT_PRIMARY,
            font=Theme.FONT_HEADER,
        )
        self.title_label.pack(side=tk.LEFT)

        close_btn = tk.Button(
            self.header,
            text="\N{MULTIPLICATION SIGN}",
            command=self._callback("on_close"),
            bg=Theme.BG_HEADER,
            fg=Theme.TEXT_SECONDARY,
            activebackground=Theme.BTN_DANGER_ACTIVE,
            activeforeground=Theme.BTN_DANGER_FG,
            relief=tk.FLAT,
            bd=0,
            width=3,
            font=(Theme.UI_FONT, 11),
            highlightthickness=0,
            cursor="hand2",
        )
        close_btn.pack(side=tk.RIGHT, padx=(2, 8), pady=8)
        _bind_hover(
            close_btn,
            normal_bg=Theme.BG_HEADER,
            hover_bg=Theme.BTN_DANGER_BG,
            normal_fg=Theme.TEXT_SECONDARY,
            hover_fg=Theme.BTN_DANGER_FG,
        )

        hide_btn = tk.Button(
            self.header,
            text="\N{MINUS SIGN}",
            command=self._withdraw,
            bg=Theme.BG_HEADER,
            fg=Theme.TEXT_SECONDARY,
            activebackground=Theme.BTN_GHOST_ACTIVE,
            activeforeground=Theme.TEXT_PRIMARY,
            relief=tk.FLAT,
            bd=0,
            width=3,
            font=(Theme.UI_FONT, 11),
            highlightthickness=0,
            cursor="hand2",
        )
        hide_btn.pack(side=tk.RIGHT, padx=(2, 0), pady=8)
        _bind_hover(
            hide_btn,
            normal_bg=Theme.BG_HEADER,
            hover_bg=Theme.BTN_GHOST_HOVER,
            normal_fg=Theme.TEXT_SECONDARY,
            hover_fg=Theme.TEXT_PRIMARY,
        )

        tk.Frame(self.header, bg=Theme.BORDER_STRONG, width=1, height=16).pack(
            side=tk.RIGHT, padx=8, pady=14
        )

        for label_text, command in (
            ("Settings", self._callback("on_settings")),
            ("History", self._callback("on_history")),
        ):
            ActionButton(
                self.header,
                text=label_text,
                command=command,
                variant="ghost",
                size="sm",
            ).pack(side=tk.RIGHT, padx=3, pady=8)

        self.mode_btn = tk.Menubutton(
            self.header,
            text=f"{_RECORD_MODES[self._record_mode.get()]} ▾",
            bg=Theme.BTN_GHOST_BG,
            fg=Theme.BTN_GHOST_FG,
            activebackground=Theme.BTN_GHOST_HOVER,
            activeforeground=Theme.BTN_GHOST_FG_HOVER,
            disabledforeground=Theme.TEXT_DISABLED,
            relief=tk.FLAT,
            bd=0,
            padx=10,
            pady=5,
            font=Theme.FONT_BTN_SM,
            highlightthickness=0,
            cursor="hand2",
            takefocus=True,
        )
        self.mode_btn.pack(side=tk.RIGHT, padx=3, pady=8)
        _bind_hover(
            self.mode_btn,
            normal_bg=Theme.BTN_GHOST_BG,
            hover_bg=Theme.BTN_GHOST_HOVER,
            normal_fg=Theme.BTN_GHOST_FG,
            hover_fg=Theme.BTN_GHOST_FG_HOVER,
        )
        self.mode_menu = _selector_menu(self.mode_btn)
        for mode, label in _RECORD_MODES.items():
            self.mode_menu.add_radiobutton(
                label=label,
                variable=self._record_mode,
                value=mode,
                selectcolor=Theme.ACCENT_SOFT,
                command=partial(self.mode_btn.configure, text=f"{label} ▾"),
            )

    def _build_body(self) -> None:
        tk.Frame(self._shell, bg=Theme.BORDER, height=1).pack(fill=tk.X)
        self.status_bar = StatusBar(self._shell)
        self.status_bar.pack(fill=tk.X)
        self.model_btn = self.status_bar.model_btn
        _bind_hover(
            self.model_btn,
            normal_bg=Theme.BG_FOOTER,
            hover_bg=Theme.BTN_GHOST_HOVER,
            normal_fg=Theme.TEXT_SECONDARY,
            hover_fg=Theme.TEXT_PRIMARY,
        )
        self.model_menu = _selector_menu(self.model_btn, postcommand=self._fill_model_menu)
        tk.Frame(self._shell, bg=Theme.SEPARATOR, height=1).pack(fill=tk.X)

        self.footer = tk.Frame(self._shell, bg=Theme.BG_FOOTER, height=54, highlightthickness=0)
        self.footer.pack(side=tk.BOTTOM, fill=tk.X)
        self.footer.pack_propagate(False)
        tk.Frame(self._shell, bg=Theme.BORDER, height=1).pack(side=tk.BOTTOM, fill=tk.X)
        self.waveform = AudioWaveform(self._shell)
        self.waveform.pack(side=tk.BOTTOM, fill=tk.X)
        tk.Frame(self._shell, bg=Theme.SEPARATOR, height=1).pack(side=tk.BOTTOM, fill=tk.X)
        self.transcript = TranscriptArea(self._shell)
        self.transcript.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

    def _build_footer(self, hotkey_label: str) -> None:
        btn_width = 10
        self.toggle_btn = ActionButton(
            self.footer,
            text="Record",
            command=lambda: self.on_toggle(self._record_mode.get()),
            variant="primary",
            width=btn_width,
        )
        self.toggle_btn.pack(side=tk.LEFT, padx=(14, 6), pady=10)
        self.rewrite_btn = ActionButton(
            self.footer,
            text="Rewrite",
            command=self._callback("on_rewrite"),
            variant="ghost",
            width=btn_width,
        )
        self.rewrite_btn.pack(side=tk.LEFT, padx=(0, 6), pady=10)

        self.undo_btn = ActionButton(
            self.footer,
            text="Undo",
            command=self._callback("on_undo"),
            variant="ghost",
            width=btn_width,
        )
        self.copy_btn = ActionButton(
            self.footer,
            text="Copy",
            command=self._copy_all,
            variant="ghost",
            width=btn_width,
        )
        self.copy_btn.pack(side=tk.LEFT, padx=(0, 6), pady=10)
        self.clear_btn = ActionButton(
            self.footer,
            text="Clear",
            command=self._clear,
            variant="ghost",
            width=btn_width,
        )
        self.clear_btn.pack(side=tk.LEFT, padx=(0, 6), pady=10)

        tk.Label(
            self.footer,
            text=hotkey_label,
            bg=Theme.BG_KEYCAP,
            fg=Theme.TEXT_SECONDARY,
            font=Theme.FONT_MONO_SM,
            padx=10,
            pady=5,
            highlightthickness=1,
            highlightbackground=Theme.BORDER,
        ).pack(side=tk.RIGHT, padx=(8, 14), pady=10)

        self.loading = LoadingSpinner(self._shell)

        for widget in (self.header, self.title_label, self.dot_canvas):
            widget.bind("<ButtonPress-1>", self._drag_start)
            widget.bind("<B1-Motion>", self._drag_motion)

    def _bind_shortcuts(self, tk_hotkey: str | None) -> None:
        self.root.bind("<Escape>", lambda _e: self._escape())
        self.root.bind("<Control-Shift-C>", lambda _e: self._copy_all())
        self.root.bind("<Control-Shift-L>", lambda _e: self._clear())
        self.root.bind("<Control-h>", lambda _e: self.on_history())
        if tk_hotkey:  # só sem backend de atalho no processo (G8)
            self.root.bind(tk_hotkey, lambda _e: self.on_dictate_shortcut())

    def _escape(self) -> None:
        if self._state in _CANCELLABLE:  # gravação, ou resposta em andamento (RF-21)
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
