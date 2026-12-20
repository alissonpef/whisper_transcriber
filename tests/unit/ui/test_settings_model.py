"""Settings window logic: hotkey capture and config updates."""

from __future__ import annotations

import pytest

from whisper_transcriber.catalog import LlmChoice
from whisper_transcriber.config import Config
from whisper_transcriber.desktop.hotkey_spec import HotkeyError
from whisper_transcriber.ui.settings_model import (
    HotkeyCapture,
    SettingsValues,
    config_updates,
    validate_hotkeys,
)


def test_hotkey_capture_builds_canonical_combo() -> None:
    cap = HotkeyCapture("windows")
    assert cap.press("Control_L") is None
    assert cap.press("Shift_L") is None
    assert cap.press("space") == "ctrl+shift+space"
    cap.release("Shift_L")
    cap.release("space")
    assert cap.press("F9") == "ctrl+f9"
    cap.release("Control_L")
    with pytest.raises(HotkeyError):  # Missing modifier.
        cap.press("a")


def test_hotkey_capture_letters_and_alt_order() -> None:
    cap = HotkeyCapture("linux")
    for mod in ("Alt_L", "Control_R"):
        cap.press(mod)
    assert cap.press("D") == "ctrl+alt+d"


def test_validate_hotkeys() -> None:
    ok = {
        "dictate": "ctrl+shift+space",
        "ask": "ctrl+alt+a",
        "ask_clipboard": "ctrl+alt+c",
        "cancel": "",
    }
    assert validate_hotkeys(ok, "windows") is None
    assert "identical" in (validate_hotkeys({**ok, "ask": "ctrl+shift+space"}, "windows") or "")
    assert "empty" in (validate_hotkeys({**ok, "dictate": ""}, "windows") or "")
    assert "modifier" in (validate_hotkeys({**ok, "ask": "a"}, "windows") or "")


def test_no_changes_means_no_updates() -> None:
    cfg = Config()
    assert config_updates(cfg, SettingsValues.from_config(cfg)) == {}


def test_updates_contain_only_changes() -> None:
    cfg = Config()
    values = SettingsValues.from_config(cfg)
    values.stt_model = "medium"
    values.ask_speak = False
    values.hotkeys["dictate"] = "ctrl+alt+d"
    assert config_updates(cfg, values) == {
        "stt": {"model": "medium"},
        "ask": {"speak": False},
        "hotkeys": {"dictate": "ctrl+alt+d"},
    }


def test_rewrite_choice_gemini_and_local() -> None:
    cfg = Config()
    gem = LlmChoice(
        "gemini:gemini-3.1-flash-lite", "gemini", "G", "d", gemini_model="gemini-3.1-flash-lite"
    )
    values = SettingsValues.from_config(cfg, gem)
    assert config_updates(cfg, values) == {
        "rewrite": {"backend": "gemini"},
        "llm.gemini": {"model": "gemini-3.1-flash-lite"},
    }
    qwen3 = LlmChoice(
        "local:Qwen/Qwen3-4B-GGUF/Qwen3-4B-Q4_K_M.gguf",
        "local",
        "Q",
        "d",
        repo_id="Qwen/Qwen3-4B-GGUF",
        filename="Qwen3-4B-Q4_K_M.gguf",
    )
    assert config_updates(cfg, SettingsValues.from_config(cfg, qwen3)) == {
        "llm.local": {"repo_id": "Qwen/Qwen3-4B-GGUF", "filename": "Qwen3-4B-Q4_K_M.gguf"}
    }
    path_choice = LlmChoice("path:C:/m.gguf", "local", "m", "d", model_path="C:/m.gguf")
    assert config_updates(cfg, SettingsValues.from_config(cfg, path_choice)) == {
        "llm.local": {"model_path": "C:/m.gguf"}
    }


def test_changing_whisper_model_clears_its_old_revision() -> None:
    cfg = Config()
    cfg.stt.revision = "1" * 40
    values = SettingsValues.from_config(cfg)
    values.stt_model = "medium"

    assert config_updates(cfg, values)["stt"] == {"model": "medium", "revision": ""}
