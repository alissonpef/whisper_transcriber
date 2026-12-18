from __future__ import annotations

import tkinter as tk
from collections.abc import Callable
from tkinter import ttk
from typing import Any, Literal

from whisper_transcriber.ui.theme import Theme, apply_ttk_theme

ButtonVariant = Literal["primary", "danger", "ghost"]
ButtonSize = Literal["md", "sm"]


class StatusBar(tk.Frame):
    """Compact bar with current state (left), metadata and model selector (right)."""

    def __init__(self, parent: tk.Misc) -> None:
        super().__init__(parent, bg=Theme.BG_FOOTER, height=32, highlightthickness=0)
        self.pack_propagate(False)

        self._state_label = tk.Label(
            self,
            text="Ready",
            bg=Theme.BG_FOOTER,
            fg=Theme.TEXT_SECONDARY,
            font=Theme.FONT_STATUS,
            anchor="w",
        )
        self._state_label.pack(side=tk.LEFT, padx=(14, 8))

        right = tk.Frame(self, bg=Theme.BG_FOOTER, highlightthickness=0)
        right.pack(side=tk.RIGHT, padx=(8, 12))

        self._meta_label = tk.Label(
            right,
            text="small · PT-BR",
            bg=Theme.BG_FOOTER,
            fg=Theme.TEXT_MUTED,
            font=Theme.FONT_MONO_SM,
            anchor="e",
        )
        self._meta_label.pack(side=tk.LEFT)

        tk.Frame(right, bg=Theme.BORDER, width=1, height=12).pack(side=tk.LEFT, padx=8, pady=10)

        self.model_btn = tk.Menubutton(
            right,
            text="Model ▾",
            bg=Theme.BG_FOOTER,
            fg=Theme.TEXT_SECONDARY,
            activebackground=Theme.BTN_GHOST_HOVER,
            activeforeground=Theme.TEXT_PRIMARY,
            relief=tk.FLAT,
            bd=0,
            padx=6,
            pady=2,
            font=Theme.FONT_MONO_SM,
            highlightthickness=0,
            cursor="hand2",
        )
        self.model_btn.pack(side=tk.LEFT)

    def set_state(self, text: str, color: str) -> None:
        self._state_label.configure(text=text, fg=color)

    def set_meta(self, text: str) -> None:
        self._meta_label.configure(text=text)


class TranscriptArea(tk.Frame):
    """Transcript editing/reading area without Tk's default white border."""

    def __init__(self, parent: tk.Misc) -> None:
        super().__init__(parent, bg=Theme.BG_SECONDARY, highlightthickness=0)
        apply_ttk_theme(self)

        self.text_widget = tk.Text(
            self,
            wrap="word",
            undo=True,
            bg=Theme.BG_SECONDARY,
            fg=Theme.TEXT_PRIMARY,
            insertbackground=Theme.ACCENT_SOFT,
            insertwidth=2,
            selectbackground=Theme.SELECT_BG,
            selectforeground=Theme.SELECT_FG,
            inactiveselectbackground=Theme.BG_HEADER,
            relief=tk.FLAT,
            bd=0,
            highlightthickness=0,
            font=Theme.FONT_TEXT,
            padx=18,
            pady=14,
            spacing1=3,
            spacing2=2,
            spacing3=4,
        )

        self.scrollbar = ttk.Scrollbar(
            self,
            orient=tk.VERTICAL,
            command=self.text_widget.yview,
            style="Studio.Vertical.TScrollbar",
        )
        self.text_widget.configure(yscrollcommand=self.scrollbar.set)

        self.text_widget.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.scrollbar.pack(side=tk.RIGHT, fill=tk.Y, padx=(0, 2), pady=4)

    def append(self, text: str) -> None:
        clean = text.strip()
        if not clean:
            return

        current = self.text_widget.get("1.0", tk.END).strip()
        prefix = " " if current else ""
        self.text_widget.insert(tk.END, f"{prefix}{clean}")
        self.text_widget.see(tk.END)

    def clear(self) -> None:
        self.text_widget.delete("1.0", tk.END)

    def set_text(self, text: str) -> None:
        self.text_widget.delete("1.0", tk.END)
        if text:
            self.text_widget.insert("1.0", text)
            self.text_widget.see(tk.END)

    def get_text(self) -> str:
        return self.text_widget.get("1.0", tk.END).strip()


class ActionButton(tk.Button):
    """Unified button (primary, danger, ghost) with consistent height and border."""

    def __init__(  # noqa: PLR0913 (UI widget configuration)
        self,
        parent: tk.Misc,
        text: str,
        command: Callable[[], object],
        variant: ButtonVariant = "ghost",
        width: int = 0,
        *,
        size: ButtonSize = "md",
        danger_hover: bool = False,
    ) -> None:
        self._variant: ButtonVariant = variant
        self._danger_hover = danger_hover
        self._hovered = False
        bg, hover_bg, active_bg, fg, hover_fg, border = self._resolve_palette(variant)

        padx = 12 if size == "md" else 10
        pady = 5 if size == "md" else 3
        font = Theme.FONT_BTN if size == "md" else Theme.FONT_BTN_SM

        kwargs: dict[str, Any] = {
            "text": text,
            "command": command,
            "bg": bg,
            "fg": fg,
            "activebackground": active_bg,
            "activeforeground": hover_fg,
            "disabledforeground": Theme.BTN_DISABLED_FG,
            "font": font,
            "relief": tk.FLAT,
            "bd": 0,
            "padx": padx,
            "pady": pady,
            "cursor": "hand2",
            "highlightthickness": 1,
            "highlightbackground": border,
            "highlightcolor": Theme.ACCENT,
        }
        if width > 0:
            kwargs["width"] = width

        super().__init__(parent, **kwargs)
        self._palette = (bg, hover_bg, active_bg, fg, hover_fg, border)

        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)

    @staticmethod
    def _resolve_palette(variant: ButtonVariant) -> tuple[str, str, str, str, str, str]:
        if variant == "primary":
            return (
                Theme.BTN_PRIMARY_BG,
                Theme.BTN_PRIMARY_HOVER,
                Theme.BTN_PRIMARY_ACTIVE,
                Theme.BTN_PRIMARY_FG,
                Theme.BTN_PRIMARY_FG,
                Theme.BTN_PRIMARY_BG,
            )
        if variant == "danger":
            return (
                Theme.BTN_DANGER_BG,
                Theme.BTN_DANGER_HOVER,
                Theme.BTN_DANGER_ACTIVE,
                Theme.BTN_DANGER_FG,
                Theme.BTN_DANGER_FG,
                Theme.BTN_DANGER_BG,
            )
        return (
            Theme.BTN_GHOST_BG,
            Theme.BTN_GHOST_HOVER,
            Theme.BTN_GHOST_ACTIVE,
            Theme.BTN_GHOST_FG,
            Theme.BTN_GHOST_FG_HOVER,
            Theme.BTN_GHOST_BORDER,
        )

    def _apply_visual_state(self) -> None:
        bg, hover_bg, active_bg, fg, hover_fg, border = self._palette
        disabled = str(self.cget("state")) == tk.DISABLED
        if disabled:
            super().configure(
                bg=Theme.BTN_DISABLED_BG,
                fg=Theme.BTN_DISABLED_FG,
                highlightbackground=Theme.BTN_DISABLED_BORDER,
                cursor="arrow",
            )
            return
        if self._hovered:
            if self._danger_hover and self._variant == "ghost":
                super().configure(
                    bg=Theme.BTN_DANGER_BG,
                    fg=Theme.BTN_DANGER_FG,
                    highlightbackground=Theme.BTN_DANGER_BG,
                    cursor="hand2",
                )
            else:
                super().configure(
                    bg=hover_bg,
                    fg=hover_fg,
                    highlightbackground=(
                        Theme.BORDER_STRONG if self._variant == "ghost" else hover_bg
                    ),
                    cursor="hand2",
                )
            return
        super().configure(
            bg=bg,
            fg=fg,
            activebackground=active_bg,
            activeforeground=hover_fg,
            highlightbackground=border,
            cursor="hand2",
        )

    def configure(self, cnf: Any = None, **kwargs: Any) -> Any:
        result = super().configure(cnf, **kwargs)
        if hasattr(self, "_palette") and (
            "state" in kwargs or (isinstance(cnf, dict) and "state" in cnf)
        ):
            self._apply_visual_state()
        return result

    config = configure

    def set_variant(self, variant: ButtonVariant) -> None:
        self._variant = variant
        self._palette = self._resolve_palette(variant)
        self._apply_visual_state()

    def _on_enter(self, _event: tk.Event[tk.Misc]) -> None:
        self._hovered = True
        self._apply_visual_state()

    def _on_leave(self, _event: tk.Event[tk.Misc]) -> None:
        self._hovered = False
        self._apply_visual_state()


class LoadingSpinner(tk.Frame):
    """Centered overlay displayed while the STT model is loading."""

    def __init__(self, parent: tk.Misc) -> None:
        super().__init__(parent, bg=Theme.BG_PRIMARY, highlightthickness=0)
        apply_ttk_theme(self)
        self._running: bool = False
        self._dot_index: int = 0
        self._message_base: str = "Whisper · PT-BR"

        center = tk.Frame(self, bg=Theme.BG_PRIMARY)
        center.place(relx=0.5, rely=0.5, anchor="center")

        self._title = tk.Label(
            center,
            text="Loading model",
            bg=Theme.BG_PRIMARY,
            fg=Theme.TEXT_PRIMARY,
            font=Theme.FONT_HEADER,
        )
        self._title.pack(pady=(0, 12))

        self._progress = ttk.Progressbar(
            center,
            mode="indeterminate",
            length=220,
            style="Studio.Horizontal.TProgressbar",
        )
        self._progress.pack(pady=(0, 10))

        self._message = tk.Label(
            center,
            text=self._message_base,
            bg=Theme.BG_PRIMARY,
            fg=Theme.TEXT_MUTED,
            font=Theme.FONT_MONO_SM,
        )
        self._message.pack()

    def show(self, message: str | None = None) -> None:
        if message is not None:
            self._message_base = message
        self.place(relx=0.0, rely=0.0, relwidth=1.0, relheight=1.0)
        self._running = True
        self._progress.start(14)
        self._animate_dots()

    def hide(self) -> None:
        self._running = False
        self._progress.stop()
        self.place_forget()

    def set_message(self, message: str) -> None:
        self._message_base = message
        self._message.configure(text=message)

    def _animate_dots(self) -> None:
        if not self._running:
            return
        dots = "." * ((self._dot_index % 3) + 1)
        self._message.configure(text=f"{self._message_base}{dots}")
        self._dot_index += 1
        self.after(350, self._animate_dots)


class AudioWaveform(tk.Frame):
    """Symmetric steel-blue acoustic meter adapted to the window width."""

    BAR_COUNT: int = 48
    BAR_WIDTH: int = 3
    BAR_GAP: int = 4
    HEIGHT: int = 32
    UPDATE_MS: int = 45

    COLOR_ACTIVE: str = Theme.WAVEFORM_ACTIVE
    COLOR_PEAK: str = Theme.WAVEFORM_PEAK
    COLOR_IDLE: str = Theme.WAVEFORM_IDLE

    def __init__(self, parent: tk.Misc) -> None:
        super().__init__(parent, bg=Theme.BG_PRIMARY, height=self.HEIGHT, highlightthickness=0)
        self.pack_propagate(False)

        self._canvas = tk.Canvas(
            self,
            height=self.HEIGHT,
            bg=Theme.BG_PRIMARY,
            highlightthickness=0,
        )
        self._canvas.pack(fill=tk.BOTH, expand=True, padx=14)

        self._bars: list[int] = []
        self._levels: list[float] = [0.0] * self.BAR_COUNT
        self._running: bool = False
        self._latest_rms: float = 0.0
        self._canvas_width: int = self.BAR_COUNT * (self.BAR_WIDTH + self.BAR_GAP)

        cy = self.HEIGHT // 2
        self._baseline = self._canvas.create_line(
            0, cy, self._canvas_width, cy, fill=Theme.SEPARATOR, width=1
        )
        for _ in range(self.BAR_COUNT):
            bar_id = self._canvas.create_rectangle(0, cy, 0, cy, fill=self.COLOR_IDLE, outline="")
            self._bars.append(bar_id)

        self._canvas.bind("<Configure>", self._on_resize)
        self._draw_bars()

    def _on_resize(self, event: tk.Event[tk.Misc]) -> None:
        self._canvas_width = max(event.width, self.BAR_COUNT * 4)
        self._draw_bars()

    def set_level(self, rms: float) -> None:
        self._latest_rms = rms

    def start(self) -> None:
        if not self._running:
            self._running = True
            self._animate()

    def stop(self) -> None:
        self._running = False
        self._latest_rms = 0.0
        self._levels = [0.0] * self.BAR_COUNT
        self._draw_bars()

    def _animate(self) -> None:
        if not self._running:
            return

        rms = min(self._latest_rms * 8.0, 1.0)
        self._levels.pop(0)
        self._levels.append(rms)
        self._latest_rms *= 0.85

        self._draw_bars()
        self.after(self.UPDATE_MS, self._animate)

    def _draw_bars(self) -> None:
        cy = self.HEIGHT // 2
        max_half = max(2, (self.HEIGHT - 8) // 2)
        total_w = self.BAR_COUNT * self.BAR_WIDTH + (self.BAR_COUNT - 1) * self.BAR_GAP
        start_x = max(0, (self._canvas_width - total_w) // 2)
        self._canvas.coords(self._baseline, start_x, cy, start_x + total_w, cy)

        idle_threshold = 0.02
        peak_threshold = 0.72
        for i, level in enumerate(self._levels):
            half_h = max(1, int(level * max_half)) if self._running else 1
            x0 = start_x + i * (self.BAR_WIDTH + self.BAR_GAP)
            x1 = x0 + self.BAR_WIDTH
            if not self._running or level <= idle_threshold:
                color = self.COLOR_IDLE
            elif level >= peak_threshold:
                color = self.COLOR_PEAK
            else:
                color = self.COLOR_ACTIVE
            self._canvas.coords(self._bars[i], x0, cy - half_h, x1, cy + half_h)
            self._canvas.itemconfig(self._bars[i], fill=color)
