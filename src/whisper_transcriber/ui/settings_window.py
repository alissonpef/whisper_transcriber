"""Settings window: models, microphone, output, hotkeys, and Gemini quotas.

Logic (hotkey capture, config changes) lives in :mod:`settings_model` and is tested without
Tk. This module contains only the view.
"""

from __future__ import annotations

import tkinter as tk
from collections.abc import Callable, Sequence
from tkinter import ttk
from typing import Any

from whisper_transcriber.catalog import LlmChoice, SttModel
from whisper_transcriber.desktop.hotkey_spec import HotkeyError
from whisper_transcriber.ui.components import ActionButton, ButtonVariant
from whisper_transcriber.ui.settings_model import (
    HotkeyCapture,
    SettingsChoices,
    SettingsValues,
    validate_hotkeys,
)
from whisper_transcriber.ui.settings_widgets import (
    ASK_BACKENDS,
    DEVICES,
    HOTKEY_LABELS,
    MIC_DEFAULT,
    OUTPUTS,
    SaveHandler,
    build_hotkey_rows,
    key_for,
    label_for,
    make_combo,
    make_hint,
    make_row,
    make_section,
    render_quota_rows,
)
from whisper_transcriber.ui.theme import Theme, apply_ttk_theme

__all__ = [
    "ASK_BACKENDS",
    "DEVICES",
    "HOTKEY_LABELS",
    "MIC_DEFAULT",
    "OUTPUTS",
    "SaveHandler",
    "SettingsWindow",
]


class SettingsWindow:
    def __init__(
        self,
        parent: tk.Misc,
        *,
        values: SettingsValues,
        choices: SettingsChoices,
        os_name: str,
        on_save: SaveHandler,
    ) -> None:
        self.closed = False
        self._values = values
        self._stt = list(choices.stt_models)
        self._llm = list(choices.llm_choices)
        self._on_save = on_save
        self._os = os_name
        self._mics = list(choices.microphones)
        self._gemini_quota = dict(choices.gemini_quota or {})
        self._capture: HotkeyCapture | None = None
        self._capturing: str | None = None
        self._hotkey_vars: dict[str, tk.StringVar] = {}
        self._hotkey_entries: dict[str, tk.Entry] = {}
        self._hotkey_buttons: dict[str, ActionButton] = {}
        self._quota_rows_frame: tk.Frame | None = None

        self.win = tk.Toplevel(parent)
        self.win.title("Settings — Whisper Transcriber")
        self.win.configure(bg=Theme.BG_PRIMARY)
        self.win.geometry("680x780")
        self.win.minsize(560, 520)
        self.win.attributes("-topmost", True)
        self.win.protocol("WM_DELETE_WINDOW", self.close)
        apply_ttk_theme(self.win)
        self._build_footer()
        self._build_body(choices.current_choice_id)
        self.win.bind("<KeyPress>", self._key_press)
        self.win.bind("<KeyRelease>", self._key_release)
        self.win.focus_force()

    def _build_footer(self) -> None:
        footer = tk.Frame(self.win, bg=Theme.BG_FOOTER)
        footer.pack(fill=tk.X, side=tk.BOTTOM)
        tk.Frame(self.win, bg=Theme.BORDER, height=1).pack(fill=tk.X, side=tk.BOTTOM)

        actions: tuple[tuple[str, Callable[[], None], ButtonVariant], ...] = (
            ("Save and restart", lambda: self._save(True), "primary"),
            ("Save (next launch)", lambda: self._save(False), "ghost"),
            ("Cancel", self.close, "ghost"),
        )
        for text, command, variant in actions:
            ActionButton(footer, text=text, command=command, variant=variant).pack(
                side=tk.LEFT, padx=(16, 0), pady=12
            )

        self.message = tk.Label(
            self.win,
            text="",
            bg=Theme.BG_PRIMARY,
            fg=Theme.COLOR_RECORDING,
            font=Theme.FONT_LABEL,
            wraplength=600,
            justify=tk.LEFT,
            anchor="w",
        )
        self.message.pack(fill=tk.X, side=tk.BOTTOM, padx=20, pady=(4, 6))

    def _build_body(self, current_choice_id: str) -> None:
        scroll_host = tk.Frame(self.win, bg=Theme.BG_PRIMARY)
        scroll_host.pack(fill=tk.BOTH, expand=True)
        self._canvas = tk.Canvas(scroll_host, bg=Theme.BG_PRIMARY, highlightthickness=0)
        scrollbar = ttk.Scrollbar(
            scroll_host,
            orient=tk.VERTICAL,
            command=self._canvas.yview,
            style="Studio.Vertical.TScrollbar",
        )
        self._canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y, padx=(0, 2), pady=4)
        self._canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        body = tk.Frame(self._canvas, bg=Theme.BG_PRIMARY, padx=22, pady=14)
        self._body_id = self._canvas.create_window((0, 0), window=body, anchor="nw")
        body.bind(
            "<Configure>", lambda _e: self._canvas.configure(scrollregion=self._canvas.bbox("all"))
        )
        self._canvas.bind(
            "<Configure>", lambda e: self._canvas.itemconfigure(self._body_id, width=e.width)
        )
        self.win.bind("<MouseWheel>", self._on_wheel)
        self.win.bind("<Button-4>", lambda _e: self._canvas.yview_scroll(-3, "units"))
        self.win.bind("<Button-5>", lambda _e: self._canvas.yview_scroll(3, "units"))
        self._build_sections(body, current_choice_id)

    def _build_sections(self, body: tk.Frame, current_choice_id: str) -> None:
        make_section(body, "Transcription (Whisper)", first=True)
        self._build_stt(body)
        make_section(body, "Microphone")
        self._build_mic(body)
        make_section(body, "Rewrite")
        self._build_rewrite(body, current_choice_id)
        make_section(body, "Ask")
        self._build_ask(body)
        make_section(body, "Quotas & keys (Gemini)")
        self._build_quota(body)
        make_section(body, "Dictation output")
        self._build_output(body)
        make_section(body, "Hotkeys")
        self._hotkey_vars, self._hotkey_entries, self._hotkey_buttons = build_hotkey_rows(
            body, self._values.hotkeys, self._start_capture
        )

    def _on_wheel(self, event: Any) -> None:
        if event.delta:
            self._canvas.yview_scroll(-1 if event.delta > 0 else 1, "units")

    def show(self) -> None:
        self.win.deiconify()
        self.win.lift()
        self.win.focus_force()

    def close(self) -> None:
        self.closed = True
        self.win.destroy()

    def _build_stt(self, parent: tk.Misc) -> None:
        names = [f"{m.name}  (downloaded)" if m.cached else m.name for m in self._stt]
        current = next(
            (n for n, m in zip(names, self._stt, strict=True) if m.name == self._values.stt_model),
            self._values.stt_model,
        )
        self.stt_combo = make_combo(make_row(parent, "Model"), names, current)
        self.stt_hint = make_hint(parent)
        self.stt_combo.bind("<<ComboboxSelected>>", lambda _e: self._show_stt_hint())
        self.device_combo = make_combo(
            make_row(parent, "Device"),
            [label for _, label in DEVICES],
            label_for(DEVICES, self._values.stt_device),
        )
        self._show_stt_hint()

    def _selected_stt(self) -> SttModel:
        return (
            self._stt[max(0, self.stt_combo.current())]
            if self.stt_combo.current() >= 0
            else next((m for m in self._stt if m.name == self._values.stt_model), self._stt[0])
        )

    def _show_stt_hint(self) -> None:
        self.stt_hint.config(text=f"{self._selected_stt().description} · Applies after restart.")

    def _build_rewrite(self, parent: tk.Misc, current_id: str) -> None:
        labels = [self._llm_label(c) for c in self._llm]
        index = next((i for i, c in enumerate(self._llm) if c.id == current_id), -1)
        self.rewrite_combo = make_combo(
            make_row(parent, "Model"), labels, labels[index] if index >= 0 else ""
        )
        self.rewrite_hint = make_hint(parent)
        self.rewrite_combo.bind("<<ComboboxSelected>>", lambda _e: self._show_rewrite_hint())
        self._show_rewrite_hint()

    @staticmethod
    def _llm_label(choice: LlmChoice) -> str:
        return choice.label if choice.available else f"{choice.label}  (unavailable)"

    def selected_rewrite(self) -> LlmChoice | None:
        i = self.rewrite_combo.current()
        return self._llm[i] if 0 <= i < len(self._llm) else None

    def _show_rewrite_hint(self) -> None:
        choice = self.selected_rewrite()
        if choice is None:
            self.rewrite_hint.config(text="Choose a local (Qwen) or cloud (Gemini) model.")
            return
        extra = "" if choice.available else f" · Unavailable: {choice.reason}."
        self.rewrite_hint.config(text=f"{choice.description}{extra}")

    def _build_ask(self, parent: tk.Misc) -> None:
        self.ask_combo = make_combo(
            make_row(parent, "Model / backend"),
            [label for _, label in ASK_BACKENDS],
            label_for(ASK_BACKENDS, self._values.ask_backend),
        )
        self.speak_var = tk.BooleanVar(value=self._values.ask_speak)
        row = make_row(parent, "Voice response")
        tk.Checkbutton(
            row,
            text="Speak the answer aloud",
            variable=self.speak_var,
            bg=Theme.BG_PRIMARY,
            fg=Theme.TEXT_PRIMARY,
            selectcolor=Theme.BG_INPUT,
            activebackground=Theme.BG_PRIMARY,
            activeforeground=Theme.TEXT_PRIMARY,
            highlightthickness=0,
            anchor="w",
            font=Theme.FONT_LABEL,
            cursor="hand2",
        ).grid(row=0, column=1, sticky="w")
        make_hint(parent).config(
            text="Ask mode uses the same model configured under Rewrite after restart."
        )

    def _build_quota(self, parent: tk.Misc) -> None:
        self.auto_rotate_var = tk.BooleanVar(value=self._values.gemini_auto_rotate)
        row = make_row(parent, "Auto-rotate")
        tk.Checkbutton(
            row,
            text="Automatically switch models and keys when a limit is reached",
            variable=self.auto_rotate_var,
            bg=Theme.BG_PRIMARY,
            fg=Theme.TEXT_PRIMARY,
            selectcolor=Theme.BG_INPUT,
            activebackground=Theme.BG_PRIMARY,
            activeforeground=Theme.TEXT_PRIMARY,
            highlightthickness=0,
            anchor="w",
            font=Theme.FONT_LABEL,
            cursor="hand2",
        ).grid(row=0, column=1, sticky="w")

        keys = list(self._gemini_quota.get("keys") or [])
        key_text = (
            ", ".join(keys) if keys else "No keys detected (set GEMINI_API_KEY or GEMINI_API_KEYS)"
        )
        key_row = make_row(parent, f"Keys ({len(keys)})")
        tk.Label(
            key_row,
            text=key_text,
            bg=Theme.BG_PRIMARY,
            fg=Theme.TEXT_PRIMARY if keys else Theme.TEXT_MUTED,
            font=Theme.FONT_MONO_SM,
            anchor="w",
            wraplength=420,
            justify=tk.LEFT,
        ).grid(row=0, column=1, sticky="w")

        summaries = list(self._gemini_quota.get("summaries") or [])
        if summaries:
            box = tk.Frame(
                parent,
                bg=Theme.BG_SECONDARY,
                highlightthickness=1,
                highlightbackground=Theme.BORDER,
                padx=12,
                pady=8,
            )
            box.pack(fill=tk.X, pady=(6, 4))
            self._quota_rows_frame = box
            self._render_quota_rows(summaries)

            on_reset = self._gemini_quota.get("on_reset")
            if callable(on_reset):
                btn_row = tk.Frame(parent, bg=Theme.BG_PRIMARY)
                btn_row.pack(fill=tk.X, pady=(4, 2))
                ActionButton(
                    btn_row,
                    text="Reset local counters",
                    command=lambda: self._reset_quota(on_reset),
                    variant="ghost",
                    size="sm",
                ).pack(side=tk.RIGHT)

    def _render_quota_rows(self, summaries: Sequence[Any]) -> None:
        if self._quota_rows_frame is not None:
            render_quota_rows(self._quota_rows_frame, summaries)

    def _reset_quota(self, on_reset: Callable[[], None]) -> None:
        on_reset()
        summaries = list(self._gemini_quota.get("summaries") or [])
        reset_items = [
            type(s)(
                model=s.model,
                display_name=s.display_name,
                rpm_used=0,
                rpm_limit=s.rpm_limit,
                rpd_used=0,
                rpd_limit=s.rpd_limit,
                wait_s=0,
                exhausted_day=False,
            )
            for s in summaries
        ]
        self._render_quota_rows(reset_items)
        self.message.config(text="Local counters reset.", fg=Theme.TEXT_BADGE_ACCENT)

    def _build_mic(self, parent: tk.Misc) -> None:
        current = self._values.audio_device
        names = [MIC_DEFAULT, *self._mics]
        if current and current not in self._mics:
            names.append(current)  # Configured but currently disconnected.
        self.mic_combo = make_combo(make_row(parent, "Audio input"), names, current or MIC_DEFAULT)
        hint = "Applies after restart."
        if not self._mics:
            hint = "No microphone detected right now · Applies after restart."
        make_hint(parent).config(text=hint)

    def _build_output(self, parent: tk.Misc) -> None:
        self.output_combo = make_combo(
            make_row(parent, "When dictation finishes"),
            [label for _, label in OUTPUTS],
            label_for(OUTPUTS, self._values.output_mode),
        )

    def _start_capture(self, key: str) -> None:
        self._end_capture()
        self._capturing = key
        self._capture = HotkeyCapture(self._os)
        self._hotkey_buttons[key].config(text="Press keys… (Esc cancels)")
        self._hotkey_entries[key].configure(highlightbackground=Theme.ACCENT)
        self.message.config(text="", fg=Theme.COLOR_RECORDING)
        self.win.focus_force()

    def _end_capture(self) -> None:
        if self._capturing is not None:
            self._hotkey_buttons[self._capturing].config(text="Change")
            self._hotkey_entries[self._capturing].configure(highlightbackground=Theme.BORDER)
        self._capturing = None
        self._capture = None

    def _key_press(self, event: tk.Event[tk.Misc]) -> str | None:
        if self._capture is None or self._capturing is None:
            return None
        if event.keysym == "Escape":
            self._end_capture()
            return "break"
        try:
            combo = self._capture.press(event.keysym)
        except HotkeyError as exc:
            self.message.config(text=f"Invalid hotkey: {exc}", fg=Theme.COLOR_RECORDING)
            return "break"
        if combo is not None:
            self._hotkey_vars[self._capturing].set(combo)
            self._end_capture()
        return "break"

    def _key_release(self, event: tk.Event[tk.Misc]) -> None:
        if self._capture is not None:
            self._capture.release(event.keysym)

    def collect(self) -> SettingsValues:
        stt = self._selected_stt()
        return SettingsValues(
            stt_model=stt.name,
            stt_device=key_for(DEVICES, self.device_combo.get()),
            rewrite_choice=self.selected_rewrite(),
            ask_backend=key_for(ASK_BACKENDS, self.ask_combo.get()),
            ask_speak=bool(self.speak_var.get()),
            output_mode=key_for(OUTPUTS, self.output_combo.get()),
            audio_device=(
                "" if self.mic_combo.get() == MIC_DEFAULT else self.mic_combo.get().strip()
            ),
            gemini_auto_rotate=bool(self.auto_rotate_var.get()),
            hotkeys={k: v.get().strip() for k, v in self._hotkey_vars.items()},
        )

    def _save(self, restart: bool) -> None:
        values = self.collect()
        error = validate_hotkeys(values.hotkeys, self._os)
        choice = values.rewrite_choice
        if error is None and choice is not None and not choice.available:
            error = f"{choice.label}: {choice.reason or 'unavailable'}"
        if error is None:
            error = self._on_save(values, restart)
        if error:
            self.message.config(text=error, fg=Theme.COLOR_RECORDING)
            return
        self.close()
