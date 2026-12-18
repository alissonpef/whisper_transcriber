"""Editing config.toml while preserving comments (settings window)."""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

from whisper_transcriber.config import EXAMPLE_CONFIG, ConfigError, load_config
from whisper_transcriber.config_edit import format_value, update_config_file, update_text


def test_format_value() -> None:
    assert format_value(True) == "true"
    assert format_value(3) == "3"
    assert format_value('action "x"') == '"action \\"x\\""'
    assert format_value(["a", "b"]) == '["a", "b"]'
    with pytest.raises(TypeError):
        format_value(object())


def test_replaces_value_and_keeps_trailing_comment() -> None:
    text = '[stt]\nmodel = "small"   # tiny|base|small\ndevice = "auto"\n[output]\nmode = "paste"\n'
    new = update_text(text, {"stt": {"model": "medium"}})
    assert 'model = "medium"  # tiny|base|small' in new
    assert 'device = "auto"' in new and 'mode = "paste"' in new


def test_same_key_in_other_section_untouched() -> None:
    text = "[a]\nenabled = true\n[b]\nenabled = true\n"
    data = tomllib.loads(update_text(text, {"b": {"enabled": False}}))
    assert data == {"a": {"enabled": True}, "b": {"enabled": False}}


def test_inserts_missing_key_and_section() -> None:
    text = '[stt]\nmodel = "small"\n\n[output]\nmode = "paste"\n'
    data = tomllib.loads(
        update_text(text, {"stt": {"device": "cuda"}, "rewrite": {"backend": "gemini"}})
    )
    assert data["stt"] == {"model": "small", "device": "cuda"}
    assert data["rewrite"] == {"backend": "gemini"}


def test_dotted_section_and_comment_with_hash_in_string() -> None:
    text = '[llm.local]\nrepo_id = "a#b"  # nota\n'
    new = update_text(text, {"llm.local": {"repo_id": "Qwen/Qwen3-4B-GGUF"}})
    assert 'repo_id = "Qwen/Qwen3-4B-GGUF"  # nota' in new


def test_real_example_roundtrip_loads(tmp_path: Path) -> None:
    target = tmp_path / "config.toml"
    target.write_text(EXAMPLE_CONFIG.read_text(encoding="utf-8"), encoding="utf-8")
    update_config_file(
        target,
        {
            "stt": {"model": "medium", "device": "cuda"},
            "hotkeys": {"dictate": "ctrl+alt+d"},
            "llm.gemini": {"model": "gemini-3.1-flash-lite"},
            "ask": {"backend": "local", "speak": False},
        },
    )
    cfg = load_config(target)
    assert (cfg.stt.model, cfg.stt.device) == ("medium", "cuda")
    assert cfg.hotkeys.dictate == "ctrl+alt+d"
    assert cfg.llm.gemini.model == "gemini-3.1-flash-lite"
    assert cfg.ask.backend == "local" and cfg.ask.speak is False
    assert "# tiny|base|small" in target.read_text(encoding="utf-8")  # comentários preservados
    assert target.with_suffix(".toml.bak").exists()


def test_invalid_result_is_not_written(tmp_path: Path) -> None:
    target = tmp_path / "config.toml"
    target.write_text('[stt]\nmodel = "small"\n', encoding="utf-8")
    with pytest.raises(ConfigError):
        update_config_file(target, {"stt": {"bad key": 1}, "x y": {"k": 1}})
    assert target.read_text(encoding="utf-8") == '[stt]\nmodel = "small"\n'


def test_multiline_list_refused() -> None:
    text = '[stt]\nlist = [\n  "a",\n]\n'
    with pytest.raises(ConfigError):
        update_text(text, {"stt": {"list": ["b"]}})
