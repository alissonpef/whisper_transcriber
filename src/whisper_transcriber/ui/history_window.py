"""History window (RF-25, T2.9): incremental search, 50 most recent, 1-click Copy.

:class:`HistoryBrowser` holds the logic (250 ms debounce, search, copy, delete) without Tk
and is tested separately. :class:`HistoryWindow` is the Tk view: a popup ``Toplevel`` with
a search field and one row per entry with **Copy** (and **Answer**, for questions) and
**Delete** buttons.
"""

from __future__ import annotations

import tkinter as tk
from collections.abc import Callable, Sequence
from datetime import datetime
from functools import partial
from tkinter import ttk
from typing import Any

from whisper_transcriber.history.store import HistoryEntry, HistoryStore
from whisper_transcriber.logging_setup import get_logger, redacted_exception
from whisper_transcriber.ui.components import ActionButton
from whisper_transcriber.ui.theme import Theme, apply_ttk_theme

log = get_logger("ui.history")

DEBOUNCE_MS = 250
LIST_LIMIT = 50
PREVIEW_CHARS = 160

Render = Callable[[Sequence[HistoryEntry]], None]


def local_time(iso: str) -> str:
    try:
        return (
            datetime.fromisoformat(iso.replace("Z", "+00:00")).astimezone().strftime("%d/%m %H:%M")
        )
    except ValueError:
        return iso[:16]


def preview(entry: HistoryEntry) -> str:
    text = " ".join(entry.text.split())
    if entry.kind == "question" and entry.answer:
        text = f"{text} → {' '.join(entry.answer.split())}"
    return text if len(text) <= PREVIEW_CHARS else text[: PREVIEW_CHARS - 1] + "…"


class HistoryBrowser:
    """Window state and actions without Tk (injected ``after``/``after_cancel``)."""

    def __init__(  # noqa: PLR0913 (explicit UI/timer DI hooks)
        self,
        store: HistoryStore,
        *,
        copy: Callable[[str], bool],
        render: Render,
        after: Callable[[int, Callable[[], None]], Any],
        after_cancel: Callable[[Any], None],
        on_status: Callable[[str], None] | None = None,
    ) -> None:
        self.store = store
        self._copy = copy
        self._render = render
        self._after = after
        self._after_cancel = after_cancel
        self._status = on_status or (lambda _text: None)
        self._pending: Any = None
        self.query = ""
        self.rows: list[HistoryEntry] = []

    def on_query_changed(self, text: str) -> None:
        self.query = text
        if self._pending is not None:
            self._after_cancel(self._pending)
        self._pending = self._after(DEBOUNCE_MS, self._fire)

    def _fire(self) -> None:
        self._pending = None
        self.refresh()

    def refresh(self) -> None:
        query = self.query.strip()
        try:
            if query:
                self.rows = list(self.store.search(query, LIST_LIMIT))
            else:
                self.rows = list(self.store.recent(LIST_LIMIT))
        except Exception as exc:  # Keep history query failures inside this boundary.
            log.warning(
                "History query failed (%s)", type(exc).__name__, exc_info=redacted_exception(exc)
            )
            self.rows = []
            self._status("Error reading history")
        self._render(self.rows)

    def copy(self, entry: HistoryEntry, *, answer: bool = False) -> bool:
        text = entry.answer if answer else entry.text
        if not text:
            return False
        ok = self._copy(text)
        self._status("✓ Copied" if ok else "Copy failed")
        return ok

    def delete(self, entry: HistoryEntry) -> bool:
        if entry.id is None:
            return False
        removed = self.store.delete(entry.id)
        self.refresh()
        self._status("Entry deleted" if removed else "Entry not found")
        return removed

    def close(self) -> None:
        if self._pending is not None:
            self._after_cancel(self._pending)
            self._pending = None


class HistoryWindow:
    """History ``Toplevel``; single instance at a time (reopening just brings it to front)."""

    def __init__(self, root: tk.Misc, store: HistoryStore, copy: Callable[[str], bool]) -> None:
        self.root = root
        self.window = tk.Toplevel(root)
        self.window.title("History — Whisper Transcriber")
        self.window.configure(bg=Theme.BG_PRIMARY)
        self.window.geometry("660x540")
        self.window.minsize(460, 340)
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        self.window.bind("<Escape>", lambda _e: self.close())
        self.closed = False
        apply_ttk_theme(self.window)

        self.browser = HistoryBrowser(
            store,
            copy=copy,
            render=self._render,
            after=self.window.after,
            after_cancel=self.window.after_cancel,
            on_status=self._set_status,
        )
        self._build()
        self.browser.refresh()
        self.search.focus_set()

    def _build(self) -> None:
        top = tk.Frame(self.window, bg=Theme.BG_HEADER, highlightthickness=0)
        top.pack(fill=tk.X)
        tk.Label(
            top,
            text="Search",
            bg=Theme.BG_HEADER,
            fg=Theme.TEXT_SECONDARY,
            font=Theme.FONT_LABEL,
        ).pack(side=tk.LEFT, padx=(14, 8), pady=11)

        self.query_var = tk.StringVar()
        self.search = tk.Entry(
            top,
            textvariable=self.query_var,
            bg=Theme.BG_INPUT,
            fg=Theme.TEXT_PRIMARY,
            insertbackground=Theme.ACCENT,
            selectbackground=Theme.SELECT_BG,
            selectforeground=Theme.SELECT_FG,
            relief=tk.FLAT,
            bd=0,
            highlightthickness=1,
            highlightbackground=Theme.BORDER,
            highlightcolor=Theme.ACCENT,
            font=Theme.FONT_LABEL,
        )
        self.search.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 8), pady=10, ipady=5)
        self.query_var.trace_add(
            "write", lambda *_a: self.browser.on_query_changed(self.query_var.get())
        )

        ActionButton(
            top,
            text="Clear",
            command=self._clear_search,
            variant="ghost",
            size="sm",
        ).pack(side=tk.RIGHT, padx=(0, 14), pady=10)

        tk.Frame(self.window, bg=Theme.BORDER, height=1).pack(fill=tk.X)

        body = tk.Frame(self.window, bg=Theme.BG_PRIMARY)
        body.pack(fill=tk.BOTH, expand=True)
        self.canvas = tk.Canvas(body, bg=Theme.BG_PRIMARY, highlightthickness=0)
        scrollbar = ttk.Scrollbar(
            body,
            orient=tk.VERTICAL,
            command=self.canvas.yview,
            style="Studio.Vertical.TScrollbar",
        )
        self.canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y, padx=(0, 2), pady=4)
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.rows_frame = tk.Frame(self.canvas, bg=Theme.BG_PRIMARY)
        self._rows_id = self.canvas.create_window((0, 0), window=self.rows_frame, anchor="nw")
        self.rows_frame.bind(
            "<Configure>", lambda _e: self.canvas.configure(scrollregion=self.canvas.bbox("all"))
        )
        self.canvas.bind(
            "<Configure>", lambda e: self.canvas.itemconfigure(self._rows_id, width=e.width)
        )
        # Binding on the Toplevel applies to all its children (bindtags) without a global handler.
        self.window.bind("<MouseWheel>", self._on_wheel)
        self.window.bind("<Button-4>", lambda _e: self.canvas.yview_scroll(-3, "units"))
        self.window.bind("<Button-5>", lambda _e: self.canvas.yview_scroll(3, "units"))

        tk.Frame(self.window, bg=Theme.BORDER, height=1).pack(fill=tk.X)
        self.status = tk.Label(
            self.window,
            text="",
            anchor="w",
            bg=Theme.BG_FOOTER,
            fg=Theme.TEXT_MUTED,
            font=Theme.FONT_CAPTION,
            padx=14,
            pady=6,
        )
        self.status.pack(fill=tk.X)

    def _clear_search(self) -> None:
        self.query_var.set("")
        self.search.focus_set()

    def _on_wheel(self, event: Any) -> None:
        if event.delta:
            self.canvas.yview_scroll(-1 if event.delta > 0 else 1, "units")

    def _button(
        self,
        parent: tk.Misc,
        text: str,
        command: Callable[[], object],
        *,
        danger_hover: bool = False,
    ) -> ActionButton:
        return ActionButton(
            parent,
            text=text,
            command=command,
            variant="ghost",
            size="sm",
            danger_hover=danger_hover,
        )

    def _render(self, rows: Sequence[HistoryEntry]) -> None:
        for child in self.rows_frame.winfo_children():
            child.destroy()
        if not rows:
            has_query = bool(self.browser.query.strip())
            empty = tk.Frame(self.rows_frame, bg=Theme.BG_PRIMARY)
            empty.pack(fill=tk.X, pady=48, padx=24)
            tk.Label(
                empty,
                text="No results found" if has_query else "No saved transcripts",
                bg=Theme.BG_PRIMARY,
                fg=Theme.TEXT_PRIMARY,
                font=Theme.FONT_SECTION,
            ).pack()
            tk.Label(
                empty,
                text=(
                    "Try a shorter term or clear the search field."
                    if has_query
                    else "Your dictations and questions will appear here automatically."
                ),
                bg=Theme.BG_PRIMARY,
                fg=Theme.TEXT_MUTED,
                font=Theme.FONT_LABEL,
            ).pack(pady=(6, 0))
        for entry in rows:
            row = tk.Frame(
                self.rows_frame,
                bg=Theme.BG_SECONDARY,
                padx=14,
                pady=10,
                highlightthickness=1,
                highlightbackground=Theme.BORDER,
            )
            row.pack(fill=tk.X, padx=14, pady=4)

            meta = tk.Frame(row, bg=Theme.BG_SECONDARY)
            meta.grid(row=0, column=0, sticky="w")
            is_question = entry.kind == "question"
            tk.Label(
                meta,
                text="QUESTION" if is_question else "DICTATION",
                bg=Theme.BG_BADGE_ACCENT if is_question else Theme.BG_BADGE_NEUTRAL,
                fg=Theme.TEXT_BADGE_ACCENT if is_question else Theme.TEXT_BADGE_NEUTRAL,
                font=Theme.FONT_CAPTION,
                padx=6,
                pady=1,
            ).pack(side=tk.LEFT, padx=(0, 8))
            tk.Label(
                meta,
                text=local_time(entry.created_at),
                bg=Theme.BG_SECONDARY,
                fg=Theme.TEXT_MUTED,
                font=Theme.FONT_MONO_SM,
            ).pack(side=tk.LEFT)

            buttons = tk.Frame(row, bg=Theme.BG_SECONDARY)
            buttons.grid(row=0, column=1, sticky="e")
            self._button(buttons, "Copy", partial(self.browser.copy, entry)).pack(
                side=tk.LEFT, padx=(0, 4)
            )
            if is_question and entry.answer:
                self._button(
                    buttons, "Answer", partial(self.browser.copy, entry, answer=True)
                ).pack(side=tk.LEFT, padx=(0, 4))
            self._button(
                buttons, "Delete", partial(self.browser.delete, entry), danger_hover=True
            ).pack(side=tk.LEFT)

            tk.Label(
                row,
                text=preview(entry),
                bg=Theme.BG_SECONDARY,
                fg=Theme.TEXT_PRIMARY,
                font=Theme.FONT_LABEL,
                justify=tk.LEFT,
                anchor="w",
                wraplength=560,
            ).grid(row=1, column=0, columnspan=2, sticky="we", pady=(8, 0))
            row.columnconfigure(0, weight=1)
        self.canvas.yview_moveto(0)
        suffix = "item" if len(rows) == 1 else "items"
        self._set_status(f"{len(rows)} {suffix}")

    def _set_status(self, text: str) -> None:
        if not self.closed:
            self.status.configure(text=text)

    def show(self) -> None:
        self.window.deiconify()
        self.window.lift()
        self.window.focus_force()
        self.browser.refresh()

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self.browser.close()
        self.window.destroy()
