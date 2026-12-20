"""Settings window with real Tk (requires graphical session; outside CI)."""

from __future__ import annotations

import tkinter as tk
from collections.abc import Iterator
from typing import Any

import pytest

from whisper_transcriber.catalog import LlmChoice, SttModel
from whisper_transcriber.config import Config
from whisper_transcriber.ui.settings_model import SettingsChoices, SettingsValues
from whisper_transcriber.ui.settings_window import MIC_DEFAULT, SettingsWindow

pytestmark = pytest.mark.desktop


@pytest.fixture(scope="module")  # Multiple tk.Tk() instances in one process break Tcl.
def root() -> Iterator[tk.Tk]:
    try:
        tk_root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"no display: {exc}")  # Environment issue, not a test failure.
    tk_root.withdraw()
    yield tk_root
    tk_root.destroy()


def make_window(root: tk.Tk, saved: list[Any], *, mic: str = "") -> SettingsWindow:
    cfg = Config()
    local = LlmChoice(id="local:a/b", kind="local", label="Local", description="d")
    gem = LlmChoice(
        id="gemini:g", kind="gemini", label="Gemini · g", description="n", gemini_model="g"
    )
    values = SettingsValues.from_config(cfg, rewrite_choice=local)
    values.audio_device = mic

    def on_save(v: SettingsValues, restart: bool) -> str | None:
        saved.append((v, restart))
        return None

    return SettingsWindow(
        root,
        values=values,
        choices=SettingsChoices(
            stt_models=[SttModel("small", "s"), SttModel("medium", "m", True)],
            llm_choices=[local, gem],
            current_choice_id=local.id,
            microphones=["Mic A", "Mic B"],
        ),
        os_name="windows",
        on_save=on_save,
    )


def test_collect_reflects_choices(root: tk.Tk) -> None:
    saved: list[Any] = []
    window = make_window(root, saved)
    window.stt_combo.current(1)
    window.mic_combo.set("Mic B")
    window.rewrite_combo.current(1)
    window.speak_var.set(False)
    values = window.collect()
    assert values.stt_model == "medium" and values.audio_device == "Mic B"
    assert values.rewrite_choice is not None and values.rewrite_choice.id == "gemini:g"
    assert values.ask_speak is False
    window.close()


def test_default_microphone_collects_empty(root: tk.Tk) -> None:
    window = make_window(root, [])
    assert window.mic_combo.get() == MIC_DEFAULT
    assert window.collect().audio_device == ""
    window.close()


def test_configured_but_disconnected_microphone_is_kept(root: tk.Tk) -> None:
    window = make_window(root, [], mic="Old Mic")
    assert window.collect().audio_device == "Old Mic"
    window.close()


def test_save_calls_handler_and_closes(root: tk.Tk) -> None:
    saved: list[Any] = []
    window = make_window(root, saved)
    window._save(True)
    assert saved and saved[0][1] is True and window.closed


def test_invalid_hotkeys_block_save(root: tk.Tk) -> None:
    saved: list[Any] = []
    window = make_window(root, saved)
    window._hotkey_vars["ask"].set(window._hotkey_vars["dictate"].get())
    window._save(False)
    assert not saved and not window.closed and "identical" in window.message.cget("text")
    window.close()
