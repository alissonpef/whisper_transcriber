"""Widget builders for :class:`whisper_transcriber.ui.popup_window.PopupWindow`."""

from __future__ import annotations

import tkinter as tk
from functools import partial
from typing import Any

from whisper_transcriber.ui.behaviors import StatusDotAnimator
from whisper_transcriber.ui.components import (
    ActionButton,
    AudioWaveform,
    LoadingSpinner,
    StatusBar,
    TranscriptArea,
)
from whisper_transcriber.ui.popup_support import RECORD_MODES, bind_hover, selector_menu
from whisper_transcriber.ui.theme import Theme


def build_header(popup: Any) -> None:
    popup.header = tk.Frame(popup._shell, bg=Theme.BG_HEADER, height=44, highlightthickness=0)
    popup.header.pack(fill=tk.X)
    popup.header.pack_propagate(False)

    popup.dot_canvas = tk.Canvas(
        popup.header, width=16, height=16, bg=Theme.BG_HEADER, highlightthickness=0
    )
    popup.dot_canvas.pack(side=tk.LEFT, padx=(14, 8))
    ring_id = popup.dot_canvas.create_oval(1, 1, 15, 15, outline=Theme.BG_HEADER, width=1)
    dot_id = popup.dot_canvas.create_oval(4, 4, 12, 12, fill=Theme.COLOR_IDLE, outline="")
    popup.dot_animator = StatusDotAnimator(popup.root, popup.dot_canvas, dot_id, ring_id)

    popup.title_label = tk.Label(
        popup.header,
        text="Whisper Transcriber",
        bg=Theme.BG_HEADER,
        fg=Theme.TEXT_PRIMARY,
        font=Theme.FONT_HEADER,
    )
    popup.title_label.pack(side=tk.LEFT)

    close_btn = tk.Button(
        popup.header,
        text="\N{MULTIPLICATION SIGN}",
        command=popup._callback("on_close"),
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
    bind_hover(
        close_btn,
        normal_bg=Theme.BG_HEADER,
        hover_bg=Theme.BTN_DANGER_BG,
        normal_fg=Theme.TEXT_SECONDARY,
        hover_fg=Theme.BTN_DANGER_FG,
    )

    hide_btn = tk.Button(
        popup.header,
        text="\N{MINUS SIGN}",
        command=popup._withdraw,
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
    bind_hover(
        hide_btn,
        normal_bg=Theme.BG_HEADER,
        hover_bg=Theme.BTN_GHOST_HOVER,
        normal_fg=Theme.TEXT_SECONDARY,
        hover_fg=Theme.TEXT_PRIMARY,
    )

    tk.Frame(popup.header, bg=Theme.BORDER_STRONG, width=1, height=16).pack(
        side=tk.RIGHT, padx=8, pady=14
    )

    for label_text, command in (
        ("Settings", popup._callback("on_settings")),
        ("History", popup._callback("on_history")),
    ):
        ActionButton(
            popup.header,
            text=label_text,
            command=command,
            variant="ghost",
            size="sm",
        ).pack(side=tk.RIGHT, padx=3, pady=8)

    popup.mode_btn = tk.Menubutton(
        popup.header,
        text=f"{RECORD_MODES[popup._record_mode.get()]} ▾",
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
    popup.mode_btn.pack(side=tk.RIGHT, padx=3, pady=8)
    bind_hover(
        popup.mode_btn,
        normal_bg=Theme.BTN_GHOST_BG,
        hover_bg=Theme.BTN_GHOST_HOVER,
        normal_fg=Theme.BTN_GHOST_FG,
        hover_fg=Theme.BTN_GHOST_FG_HOVER,
    )
    popup.mode_menu = selector_menu(popup.mode_btn)
    for mode, label in RECORD_MODES.items():
        popup.mode_menu.add_radiobutton(
            label=label,
            variable=popup._record_mode,
            value=mode,
            selectcolor=Theme.ACCENT_SOFT,
            command=partial(popup.mode_btn.configure, text=f"{label} ▾"),
        )


def build_body(popup: Any) -> None:
    tk.Frame(popup._shell, bg=Theme.BORDER, height=1).pack(fill=tk.X)
    popup.status_bar = StatusBar(popup._shell)
    popup.status_bar.pack(fill=tk.X)
    popup.model_btn = popup.status_bar.model_btn
    bind_hover(
        popup.model_btn,
        normal_bg=Theme.BG_FOOTER,
        hover_bg=Theme.BTN_GHOST_HOVER,
        normal_fg=Theme.TEXT_SECONDARY,
        hover_fg=Theme.TEXT_PRIMARY,
    )
    popup.model_menu = selector_menu(popup.model_btn, postcommand=popup._fill_model_menu)
    tk.Frame(popup._shell, bg=Theme.SEPARATOR, height=1).pack(fill=tk.X)

    popup.footer = tk.Frame(popup._shell, bg=Theme.BG_FOOTER, height=54, highlightthickness=0)
    popup.footer.pack(side=tk.BOTTOM, fill=tk.X)
    popup.footer.pack_propagate(False)
    tk.Frame(popup._shell, bg=Theme.BORDER, height=1).pack(side=tk.BOTTOM, fill=tk.X)
    popup.waveform = AudioWaveform(popup._shell)
    popup.waveform.pack(side=tk.BOTTOM, fill=tk.X)
    tk.Frame(popup._shell, bg=Theme.SEPARATOR, height=1).pack(side=tk.BOTTOM, fill=tk.X)
    popup.transcript = TranscriptArea(popup._shell)
    popup.transcript.pack(side=tk.TOP, fill=tk.BOTH, expand=True)


def build_footer(popup: Any, hotkey_label: str) -> None:
    btn_width = 10
    popup.toggle_btn = ActionButton(
        popup.footer,
        text="Record",
        command=lambda: popup.on_toggle(popup._record_mode.get()),
        variant="primary",
        width=btn_width,
    )
    popup.toggle_btn.pack(side=tk.LEFT, padx=(14, 6), pady=10)
    popup.rewrite_btn = ActionButton(
        popup.footer,
        text="Rewrite",
        command=popup._callback("on_rewrite"),
        variant="ghost",
        width=btn_width,
    )
    popup.rewrite_btn.pack(side=tk.LEFT, padx=(0, 6), pady=10)

    popup.undo_btn = ActionButton(
        popup.footer,
        text="Undo",
        command=popup._callback("on_undo"),
        variant="ghost",
        width=btn_width,
    )
    popup.copy_btn = ActionButton(
        popup.footer,
        text="Copy",
        command=popup._copy_all,
        variant="ghost",
        width=btn_width,
    )
    popup.copy_btn.pack(side=tk.LEFT, padx=(0, 6), pady=10)
    popup.clear_btn = ActionButton(
        popup.footer,
        text="Clear",
        command=popup._clear,
        variant="ghost",
        width=btn_width,
    )
    popup.clear_btn.pack(side=tk.LEFT, padx=(0, 6), pady=10)

    tk.Label(
        popup.footer,
        text=hotkey_label,
        bg=Theme.BG_KEYCAP,
        fg=Theme.TEXT_SECONDARY,
        font=Theme.FONT_MONO_SM,
        padx=10,
        pady=5,
        highlightthickness=1,
        highlightbackground=Theme.BORDER,
    ).pack(side=tk.RIGHT, padx=(8, 14), pady=10)

    popup.loading = LoadingSpinner(popup._shell)

    for widget in (popup.header, popup.title_label, popup.dot_canvas):
        widget.bind("<ButtonPress-1>", popup._drag_start)
        widget.bind("<B1-Motion>", popup._drag_motion)
