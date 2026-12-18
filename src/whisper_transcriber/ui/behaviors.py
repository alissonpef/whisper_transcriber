from __future__ import annotations

import contextlib
import tkinter as tk

from whisper_transcriber.ui.theme import Theme


class StatusDotAnimator:
    """Header status indicator: steady dot with a subtle ring while recording."""

    def __init__(
        self,
        root: tk.Tk,
        canvas: tk.Canvas,
        dot_id: int,
        ring_id: int | None = None,
    ) -> None:
        self._root = root
        self._canvas = canvas
        self._dot_id = dot_id
        self._ring_id = ring_id
        self._state: str = "IDLE"
        self._pulse: bool = False
        self._job: str | None = None

    def set_state(self, state: str) -> None:
        self._state = state
        self._render()

    def stop(self) -> None:
        if self._job is not None:
            with contextlib.suppress(tk.TclError):
                self._root.after_cancel(self._job)
            self._job = None

    def _set_ring(self, color: str) -> None:
        if self._ring_id is not None:
            self._canvas.itemconfig(self._ring_id, outline=color)

    def _render(self) -> None:
        self.stop()
        if self._state == "RECORDING":
            self._pulse = not self._pulse
            self._canvas.itemconfig(
                self._dot_id, fill=Theme.DOT_PULSE_1 if self._pulse else Theme.DOT_ACTIVE
            )
            self._set_ring(Theme.DOT_RING_ON if self._pulse else Theme.BG_HEADER)
            self._job = self._root.after(520, self._render)
            return

        self._set_ring(Theme.BG_HEADER)
        if self._state in {"LOADING", "PROCESSING"}:
            self._pulse = not self._pulse
            color = Theme.COLOR_PROCESSING if self._pulse else Theme.BORDER_STRONG
            self._canvas.itemconfig(self._dot_id, fill=color)
            self._job = self._root.after(320, self._render)
            return

        if self._state == "SPEAKING":
            self._canvas.itemconfig(self._dot_id, fill=Theme.COLOR_SUCCESS)
            return

        self._canvas.itemconfig(self._dot_id, fill=Theme.COLOR_IDLE)


def fade_in(root: tk.Tk, alpha: float = 0.0) -> None:
    """Quick fade-in transition (~120 ms) when displaying the popup."""
    with contextlib.suppress(tk.TclError):
        if alpha >= 1.0:
            root.attributes("-alpha", 1.0)
            return
        root.attributes("-alpha", alpha)
        root.after(15, fade_in, root, min(1.0, alpha + 0.14))
