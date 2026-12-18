"""Visual tokens for the "Studio Desk" identity (see DESIGN.md) and shared TTK theme."""

from __future__ import annotations

import sys
import tkinter as tk
from tkinter import ttk


def _platform_fonts() -> tuple[str, str]:
    if sys.platform == "win32":
        return "Segoe UI", "Consolas"
    if sys.platform == "darwin":
        return "Helvetica Neue", "Menlo"
    return "DejaVu Sans", "DejaVu Sans Mono"


_UI_FONT, _MONO_FONT = _platform_fonts()


class Theme:
    """Semantic color and typography tokens (neutral graphite + muted steel blue)."""

    # Neutral graphite surfaces without purple, green, or orange undertones.
    BG_PRIMARY: str = "#141413"
    BG_SECONDARY: str = "#1B1B19"
    BG_HEADER: str = "#1F1F1D"
    BG_FOOTER: str = "#171715"
    BG_INPUT: str = "#181816"
    BG_KEYCAP: str = "#1E1E1C"
    BG_BADGE_ACCENT: str = "#1E283B"
    BG_BADGE_NEUTRAL: str = "#252523"

    # Typography hierarchy.
    TEXT_PRIMARY: str = "#ECEAE4"
    TEXT_SECONDARY: str = "#B0ACA4"
    TEXT_MUTED: str = "#8C8982"
    TEXT_DISABLED: str = "#686660"
    TEXT_BADGE_ACCENT: str = "#93B7FA"
    TEXT_BADGE_NEUTRAL: str = "#B8B5AE"

    # Semantic states use neither green nor orange.
    COLOR_RECORDING: str = "#E06060"
    COLOR_IDLE: str = "#7A7872"
    COLOR_PROCESSING: str = "#85ADF7"
    COLOR_SUCCESS: str = "#E2E6EE"

    # High-contrast primary action.
    BTN_PRIMARY_BG: str = "#ECEAE4"
    BTN_PRIMARY_HOVER: str = "#F7F5F0"
    BTN_PRIMARY_ACTIVE: str = "#D5D2CA"
    BTN_PRIMARY_FG: str = "#141413"

    # Recording and danger actions.
    BTN_DANGER_BG: str = "#B83535"
    BTN_DANGER_HOVER: str = "#A32B2B"
    BTN_DANGER_ACTIVE: str = "#8F2424"
    BTN_DANGER_FG: str = "#FAF8F5"

    # Secondary actions.
    BTN_GHOST_BG: str = "#222220"
    BTN_GHOST_HOVER: str = "#2D2D2A"
    BTN_GHOST_ACTIVE: str = "#1A1A18"
    BTN_GHOST_FG: str = "#DDDAD2"
    BTN_GHOST_FG_HOVER: str = "#F2F0EA"
    BTN_GHOST_BORDER: str = "#33322E"

    # Disabled state.
    BTN_DISABLED_BG: str = "#1A1A18"
    BTN_DISABLED_FG: str = "#686660"
    BTN_DISABLED_BORDER: str = "#262522"

    # Borders and steel-blue accent.
    BORDER_OUTER: str = "#383733"
    BORDER: str = "#2B2A27"
    BORDER_STRONG: str = "#45433E"
    SEPARATOR: str = "#242320"
    ACCENT: str = "#5A8DEE"
    ACCENT_SOFT: str = "#85ADF7"
    ACCENT_ON: str = "#10141D"

    # Selection and progress.
    SELECT_BG: str = "#22324F"
    SELECT_FG: str = "#ECEAE4"
    PROGRESS_TROUGH: str = "#252523"

    # Status indicator and audio meter.
    DOT_ACTIVE: str = "#E06060"
    DOT_PULSE_1: str = "#F07A7A"
    DOT_RING_ON: str = "#5A2828"
    WAVEFORM_ACTIVE: str = "#5A8DEE"
    WAVEFORM_PEAK: str = "#85ADF7"
    WAVEFORM_IDLE: str = "#2E2E2B"

    # Native fonts per platform.
    UI_FONT: str = _UI_FONT
    MONO_FONT: str = _MONO_FONT
    FONT_HEADER: tuple[str, int, str] = (_UI_FONT, 10, "bold")
    FONT_SECTION: tuple[str, int, str] = (_UI_FONT, 10, "bold")
    FONT_TEXT: tuple[str, int] = (_UI_FONT, 11)
    FONT_STATUS: tuple[str, int, str] = (_UI_FONT, 9, "bold")
    FONT_BTN: tuple[str, int, str] = (_UI_FONT, 9, "bold")
    FONT_BTN_SM: tuple[str, int] = (_UI_FONT, 9)
    FONT_LABEL: tuple[str, int] = (_UI_FONT, 9)
    FONT_CAPTION: tuple[str, int] = (_UI_FONT, 8)
    FONT_MONO: tuple[str, int] = (_MONO_FONT, 9)
    FONT_MONO_SM: tuple[str, int] = (_MONO_FONT, 8)


def apply_ttk_theme(widget: tk.Misc) -> ttk.Style:
    """Apply dark TTK styles (clam) consistently to any window."""
    style = ttk.Style(widget)
    if style.theme_use() != "clam":
        style.theme_use("clam")

    style.configure(
        "Studio.Vertical.TScrollbar",
        background=Theme.BORDER_STRONG,
        troughcolor=Theme.BG_SECONDARY,
        arrowcolor=Theme.BG_SECONDARY,
        bordercolor=Theme.BG_SECONDARY,
        darkcolor=Theme.BORDER_STRONG,
        lightcolor=Theme.BORDER_STRONG,
        gripcount=0,
        arrowsize=0,
        width=8,
    )
    style.map(
        "Studio.Vertical.TScrollbar",
        background=[("active", Theme.TEXT_MUTED), ("pressed", Theme.ACCENT)],
    )

    style.configure(
        "Studio.Horizontal.TProgressbar",
        background=Theme.ACCENT,
        troughcolor=Theme.PROGRESS_TROUGH,
        bordercolor=Theme.PROGRESS_TROUGH,
        lightcolor=Theme.ACCENT,
        darkcolor=Theme.ACCENT,
        thickness=4,
    )

    style.configure(
        "TCombobox",
        fieldbackground=Theme.BG_INPUT,
        background=Theme.BG_HEADER,
        foreground=Theme.TEXT_PRIMARY,
        arrowcolor=Theme.TEXT_SECONDARY,
        bordercolor=Theme.BORDER,
        lightcolor=Theme.BG_INPUT,
        darkcolor=Theme.BG_INPUT,
        selectbackground=Theme.BG_INPUT,
        selectforeground=Theme.TEXT_PRIMARY,
        padding=(8, 5),
    )
    style.map(
        "TCombobox",
        fieldbackground=[("readonly", Theme.BG_INPUT), ("disabled", Theme.BTN_DISABLED_BG)],
        foreground=[("readonly", Theme.TEXT_PRIMARY), ("disabled", Theme.TEXT_DISABLED)],
        bordercolor=[("focus", Theme.ACCENT), ("hover", Theme.BORDER_STRONG)],
        arrowcolor=[("hover", Theme.TEXT_PRIMARY)],
    )

    top = widget.winfo_toplevel()
    top.option_add("*Font", Theme.FONT_LABEL)
    top.option_add("*TCombobox*Listbox.background", Theme.BG_HEADER)
    top.option_add("*TCombobox*Listbox.foreground", Theme.TEXT_PRIMARY)
    top.option_add("*TCombobox*Listbox.selectBackground", Theme.ACCENT)
    top.option_add("*TCombobox*Listbox.selectForeground", Theme.ACCENT_ON)
    top.option_add("*TCombobox*Listbox.font", Theme.FONT_LABEL)
    return style
