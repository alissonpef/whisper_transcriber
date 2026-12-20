"""Shared constants and widget helpers for the settings window."""

from __future__ import annotations

import tkinter as tk
from collections.abc import Callable, Sequence
from functools import partial
from tkinter import ttk
from typing import Any

from whisper_transcriber.ui.components import ActionButton
from whisper_transcriber.ui.settings_model import SettingsValues
from whisper_transcriber.ui.theme import Theme

HOTKEY_LABELS = (
    ("dictate", "Dictate"),
    ("ask", "Ask"),
    ("ask_clipboard", "Ask + clipboard"),
    ("cancel", "Cancel (optional)"),
)
DEVICES = (("auto", "Auto"), ("cuda", "GPU (CUDA)"), ("cpu", "CPU"))
ASK_BACKENDS = (
    ("auto", "Auto (Gemini if allowed, otherwise local)"),
    ("local", "Local only"),
    ("gemini", "Gemini only (cloud)"),
)
MIC_DEFAULT = "System default"
OUTPUTS = (("paste", "Paste into focused app"), ("clipboard", "Copy only"), ("none", "None"))

# on_save(values, restart) returns an error message or None on success.
SaveHandler = Callable[[SettingsValues, bool], "str | None"]


def label_for(options: Sequence[tuple[str, str]], value: str) -> str:
    return next((label for key, label in options if key == value), options[0][1])


def key_for(options: Sequence[tuple[str, str]], label: str) -> str:
    return next((key for key, text in options if text == label), options[0][0])


def make_section(parent: tk.Misc, title: str, *, first: bool = False) -> None:
    tk.Label(
        parent,
        text=title,
        bg=Theme.BG_PRIMARY,
        fg=Theme.TEXT_PRIMARY,
        font=Theme.FONT_SECTION,
        anchor="w",
    ).pack(fill=tk.X, pady=(4 if first else 18, 5))
    tk.Frame(parent, bg=Theme.BORDER, height=1).pack(fill=tk.X, pady=(0, 8))


def make_row(parent: tk.Misc, label: str) -> tk.Frame:
    row = tk.Frame(parent, bg=Theme.BG_PRIMARY)
    row.pack(fill=tk.X, pady=3)
    row.columnconfigure(0, minsize=168)
    row.columnconfigure(1, weight=1)
    tk.Label(
        row,
        text=label,
        anchor="w",
        bg=Theme.BG_PRIMARY,
        fg=Theme.TEXT_SECONDARY,
        font=Theme.FONT_LABEL,
    ).grid(row=0, column=0, sticky="w", padx=(0, 12))
    return row


def make_hint(parent: tk.Misc) -> tk.Label:
    hint = tk.Label(
        parent,
        text="",
        bg=Theme.BG_PRIMARY,
        fg=Theme.TEXT_MUTED,
        font=Theme.FONT_CAPTION,
        wraplength=430,
        justify=tk.LEFT,
        anchor="w",
    )
    hint.pack(fill=tk.X, padx=(168, 8), pady=(2, 6))
    return hint


def make_combo(row: tk.Frame, values: Sequence[str], current: str) -> ttk.Combobox:
    combo = ttk.Combobox(row, values=list(values), state="readonly", font=Theme.FONT_LABEL)
    combo.set(current)
    combo.grid(row=0, column=1, sticky="ew")
    return combo


def render_quota_rows(frame: tk.Frame, summaries: Sequence[Any]) -> None:
    for child in frame.winfo_children():
        child.destroy()
    frame.columnconfigure(0, weight=1)
    frame.columnconfigure(1, minsize=100)
    frame.columnconfigure(2, minsize=120)
    frame.columnconfigure(3, minsize=120)

    for idx, item in enumerate(summaries):
        tk.Label(
            frame,
            text=item.display_name,
            bg=Theme.BG_SECONDARY,
            fg=Theme.TEXT_PRIMARY,
            font=Theme.FONT_LABEL,
            anchor="w",
        ).grid(row=idx, column=0, sticky="w", pady=2)
        tk.Label(
            frame,
            text=f"{item.rpm_used}/{item.rpm_limit} min",
            bg=Theme.BG_SECONDARY,
            fg=Theme.TEXT_MUTED,
            font=Theme.FONT_MONO_SM,
            anchor="e",
        ).grid(row=idx, column=1, sticky="e", padx=8)
        tk.Label(
            frame,
            text=f"{item.rpd_used}/{item.rpd_limit} day",
            bg=Theme.BG_SECONDARY,
            fg=Theme.TEXT_MUTED,
            font=Theme.FONT_MONO_SM,
            anchor="e",
        ).grid(row=idx, column=2, sticky="e", padx=8)
        status_color = (
            Theme.COLOR_RECORDING
            if item.exhausted_day
            else (Theme.COLOR_PROCESSING if item.wait_s > 0 else Theme.TEXT_BADGE_ACCENT)
        )
        status_text = (
            "exhausted today"
            if item.exhausted_day
            else (f"wait {item.wait_s}s" if item.wait_s > 0 else "available")
        )
        tk.Label(
            frame,
            text=status_text,
            bg=Theme.BG_SECONDARY,
            fg=status_color,
            font=Theme.FONT_CAPTION,
            anchor="e",
        ).grid(row=idx, column=3, sticky="e")


def build_hotkey_rows(
    parent: tk.Misc,
    hotkeys: dict[str, str],
    on_start_capture: Callable[[str], None],
) -> tuple[dict[str, tk.StringVar], dict[str, tk.Entry], dict[str, ActionButton]]:
    vars_map: dict[str, tk.StringVar] = {}
    entries: dict[str, tk.Entry] = {}
    buttons: dict[str, ActionButton] = {}
    for key, label in HOTKEY_LABELS:
        row = make_row(parent, label)
        controls = tk.Frame(row, bg=Theme.BG_PRIMARY)
        controls.grid(row=0, column=1, sticky="ew")
        controls.columnconfigure(0, weight=1)

        var = tk.StringVar(value=hotkeys.get(key, ""))
        vars_map[key] = var
        entry = tk.Entry(
            controls,
            textvariable=var,
            state="readonly",
            readonlybackground=Theme.BG_INPUT,
            fg=Theme.TEXT_PRIMARY,
            relief=tk.FLAT,
            bd=0,
            highlightthickness=1,
            highlightbackground=Theme.BORDER,
            highlightcolor=Theme.ACCENT,
            font=Theme.FONT_MONO,
        )
        entry.grid(row=0, column=0, sticky="ew", ipady=5)
        entries[key] = entry

        button = ActionButton(
            controls,
            text="Change",
            command=partial(on_start_capture, key),
            variant="ghost",
            size="sm",
        )
        button.grid(row=0, column=1, padx=(8, 0))
        buttons[key] = button
        if key == "cancel":
            ActionButton(
                controls,
                text="Clear",
                command=lambda: vars_map["cancel"].set(""),
                variant="ghost",
                size="sm",
            ).grid(row=0, column=2, padx=(6, 0))
    return vars_map, entries, buttons
