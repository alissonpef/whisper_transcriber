"""Configuration: defaults < ``config.toml`` < legacy env vars (RF-11, Section 5.7).

Manual validation (zero dependencies): any error raises :class:`ConfigError` with the key
path, e.g. ``stt.model: 'large-v4' not supported``.
"""

from __future__ import annotations

import dataclasses
import logging
import os
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from whisper_transcriber.config_schema import (
    AUDIO_BLOCK_SAMPLES,
    AUDIO_SAMPLE_RATE_HZ,
    COMPUTE_TYPES,
    HOST_APIS,
    LOG_LEVELS,
    OUTPUT_MODES,
    PASTE_COMBOS,
    STT_DEVICES,
    STT_MODELS,
    AppSection,
    AskSection,
    AudioSection,
    Config,
    ConfigError,
    DesktopLinux,
    DesktopMacos,
    DesktopSection,
    DesktopWindows,
    HistorySection,
    HotkeysSection,
    LlmGemini,
    LlmLocal,
    LlmSection,
    LoggingSection,
    OutputSection,
    PrivacySection,
    RewriteSection,
    SttSection,
    TtsSection,
)
from whisper_transcriber.desktop.hotkey_spec import HotkeyError, parse_hotkey
from whisper_transcriber.paths import AppPaths, OSName, current_os, resolve_paths

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
_PACKAGE_DATA = Path(__file__).resolve().parent / "_data"  # Installed wheel (force-include).

__all__ = [
    "AUDIO_BLOCK_SAMPLES",
    "AUDIO_SAMPLE_RATE_HZ",
    "COMPUTE_TYPES",
    "EXAMPLE_CONFIG",
    "EXAMPLE_GLOSSARY",
    "HOST_APIS",
    "ICON_PATH",
    "LOG_LEVELS",
    "OUTPUT_MODES",
    "PASTE_COMBOS",
    "REPO_ROOT",
    "STT_DEVICES",
    "STT_MODELS",
    "AppSection",
    "AskSection",
    "AudioSection",
    "Config",
    "ConfigError",
    "DesktopLinux",
    "DesktopMacos",
    "DesktopSection",
    "DesktopWindows",
    "HistorySection",
    "HotkeysSection",
    "LlmGemini",
    "LlmLocal",
    "LlmSection",
    "LoggingSection",
    "OutputSection",
    "PrivacySection",
    "RewriteSection",
    "SttSection",
    "TtsSection",
    "init_config_file",
    "load_config",
    "validate",
]


def _resource(installed: str, checkout: Path) -> Path:
    candidate = _PACKAGE_DATA / installed
    return candidate if candidate.is_file() else checkout


ICON_PATH = _PACKAGE_DATA / "icon.png"
EXAMPLE_CONFIG = _resource("config.example.toml", REPO_ROOT / "configs" / "config.example.toml")
EXAMPLE_GLOSSARY = _resource("hotwords.example.txt", REPO_ROOT / "configs" / "hotwords.example.txt")


# ---------------------------------------------------------------------------- loading


def _check_number(key: str, value: Any, expected: int | float) -> int | float:
    if isinstance(expected, int):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{key}: expected integer, got {value!r}")
        return value
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ConfigError(f"{key}: expected number, got {value!r}")
    return float(value)


def _check_type(key: str, value: Any, expected: Any) -> Any:
    if isinstance(expected, bool):
        if not isinstance(value, bool):
            raise ConfigError(f"{key}: expected true/false, got {value!r}")
        return value
    if isinstance(expected, int | float):
        return _check_number(key, value, expected)
    if isinstance(expected, str):
        if not isinstance(value, str):
            raise ConfigError(f"{key}: expected string, got {value!r}")
        return value
    if isinstance(expected, list):
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            raise ConfigError(f"{key}: expected list of strings, got {value!r}")
        return list(value)
    raise ConfigError(f"{key}: unsupported type")


def _merge(target: Any, data: Mapping[str, Any], prefix: str) -> None:
    for name, value in data.items():
        key = f"{prefix}.{name}" if prefix else name
        if not hasattr(target, name) or name in {"os_name", "paths", "source"}:
            raise ConfigError(f"{key}: unknown key")
        current = getattr(target, name)
        if dataclasses.is_dataclass(current):
            if not isinstance(value, Mapping):
                raise ConfigError(f"{key}: expected a [{key}] section")
            _merge(current, value, key)
        else:
            setattr(target, name, _check_type(key, value, current))


def _choice(key: str, value: str, allowed: tuple[str, ...]) -> None:
    if value not in allowed:
        raise ConfigError(f"{key}: {value!r} not supported (options: {', '.join(allowed)})")


def _range(key: str, value: float, low: float, high: float) -> None:
    if not low <= value <= high:
        raise ConfigError(f"{key}: {value} out of range [{low}, {high}]")


def validate(cfg: Config) -> Config:
    """Validate enums, ranges, and hotkeys; raises :class:`ConfigError`."""
    _choice("audio.host_api", cfg.audio.host_api, HOST_APIS)
    if cfg.audio.sample_rate != AUDIO_SAMPLE_RATE_HZ:
        raise ConfigError("audio.sample_rate: fixed at 16000 (Whisper/Silero)")
    if cfg.audio.block_size != AUDIO_BLOCK_SAMPLES:
        raise ConfigError("audio.block_size: fixed at 512 (Silero window at 16 kHz)")
    _range("audio.tail_grace_ms", cfg.audio.tail_grace_ms, 0, 1000)
    _range("audio.endpoint_silence_ms", cfg.audio.endpoint_silence_ms, 300, 3000)
    _range("audio.max_segment_s", cfg.audio.max_segment_s, 5, 30)
    _range("audio.min_speech_ms", cfg.audio.min_speech_ms, 0, 2000)
    _range("audio.vad_threshold", cfg.audio.vad_threshold, 0.05, 0.95)
    _range("audio.energy_gate_dbfs", cfg.audio.energy_gate_dbfs, -90, 0)

    _choice("stt.model", cfg.stt.model, STT_MODELS)
    _choice("stt.device", cfg.stt.device, STT_DEVICES)
    _choice("stt.compute_type", cfg.stt.compute_type, COMPUTE_TYPES)
    if cfg.stt.device == "mps" and cfg.os_name != "macos":
        raise ConfigError("stt.device: 'mps' is only available on macOS")
    _range("stt.beam_size", cfg.stt.beam_size, 1, 10)
    _range("stt.context_tail_words", cfg.stt.context_tail_words, 0, 100)
    _range("stt.glossary_token_budget", cfg.stt.glossary_token_budget, 0, 200)

    _choice("output.mode", cfg.output.mode, OUTPUT_MODES)
    _choice("output.paste_combo", cfg.output.paste_combo, PASTE_COMBOS)
    _choice("output.terminal_paste_combo", cfg.output.terminal_paste_combo, PASTE_COMBOS[1:])
    if "cmd" in cfg.output.paste_combo and cfg.os_name != "macos":
        raise ConfigError("output.paste_combo: 'cmd' is only available on macOS")
    _range("output.restore_delay_ms", cfg.output.restore_delay_ms, 0, 5000)
    _range("output.focus_settle_ms", cfg.output.focus_settle_ms, 0, 2000)

    _validate_desktop(cfg.desktop)
    _validate_services(cfg)
    _validate_hotkeys(cfg)
    return cfg


def _validate_desktop(desktop: DesktopSection) -> None:
    _choice(
        "desktop.linux.injector",
        desktop.linux.injector,
        ("auto", "xdotool", "wtype", "ydotool", "clipboard"),
    )
    _choice(
        "desktop.linux.clipboard",
        desktop.linux.clipboard,
        ("auto", "wl-clipboard", "xclip", "pyperclip"),
    )
    _choice("desktop.linux.hotkeys", desktop.linux.hotkeys, ("auto", "pynput", "external"))
    _choice(
        "desktop.windows.injector",
        desktop.windows.injector,
        ("auto", "sendinput", "pynput", "clipboard"),
    )
    _choice("desktop.windows.clipboard", desktop.windows.clipboard, ("auto", "pyperclip"))
    _choice(
        "desktop.windows.hotkeys",
        desktop.windows.hotkeys,
        ("auto", "registerhotkey", "pynput", "external"),
    )
    _choice(
        "desktop.macos.injector",
        desktop.macos.injector,
        ("auto", "cgevent", "osascript", "clipboard"),
    )
    _choice("desktop.macos.clipboard", desktop.macos.clipboard, ("auto", "pbcopy"))
    _choice("desktop.macos.hotkeys", desktop.macos.hotkeys, ("auto", "pynput", "external"))


def _validate_services(cfg: Config) -> None:
    _range("llm.local.n_ctx", cfg.llm.local.n_ctx, 512, 32768)
    _range("llm.local.temperature", cfg.llm.local.temperature, 0, 2)
    _range("llm.local.n_gpu_layers", cfg.llm.local.n_gpu_layers, -1, 1000)
    _range("llm.local.unload_after_s", cfg.llm.local.unload_after_s, 0, 86_400)
    _choice("ask.backend", cfg.ask.backend, ("local", "gemini", "auto"))
    _choice("rewrite.backend", cfg.rewrite.backend, ("local", "gemini"))
    _choice("ask.use_clipboard", cfg.ask.use_clipboard, ("never", "always", "hotkey"))
    _range("ask.clipboard_max_chars", cfg.ask.clipboard_max_chars, 0, 100_000)
    _range("ask.max_tokens", cfg.ask.max_tokens, 16, 4096)
    _choice("tts.engine", cfg.tts.engine, ("piper",))
    _range("tts.length_scale", cfg.tts.length_scale, 0.5, 2.0)
    _range("tts.download_timeout_s", cfg.tts.download_timeout_s, 1, 3600)
    _range("history.retention_days", cfg.history.retention_days, 0, 36_500)
    _choice("privacy.cloud_clipboard", cfg.privacy.cloud_clipboard, ("never", "confirm", "always"))
    _choice("logging.level", cfg.logging.level.upper(), LOG_LEVELS)


def _validate_hotkeys(cfg: Config) -> None:
    seen: dict[frozenset[str] | tuple[frozenset[str], str], str] = {}
    for name in ("dictate", "ask", "ask_clipboard", "cancel"):
        combo = getattr(cfg.hotkeys, name)
        if not combo:
            continue
        key = f"hotkeys.{name}"
        try:
            spec = parse_hotkey(combo, os_name=cfg.os_name)
        except HotkeyError as exc:
            raise ConfigError(f"{key}: {exc}") from exc
        ident = (spec.modifiers, spec.key)
        if ident in seen:
            raise ConfigError(f"{key}: duplicate hotkey of hotkeys.{seen[ident]}")
        seen[ident] = name


_LEGACY_ENV = {
    "WHISPER_DEVICE": ("device", ("cuda", "cpu")),
    "WHISPER_MODEL": ("model", STT_MODELS),
    "WHISPER_COMPUTE_TYPE": ("compute_type", COMPUTE_TYPES[1:]),
}


def _apply_legacy_env(cfg: Config, env: Mapping[str, str]) -> None:
    for var, (attr, allowed) in _LEGACY_ENV.items():
        raw = env.get(var)
        if raw is None:
            continue
        value = raw.strip().lower()
        if value in allowed:
            if attr == "model" and value != cfg.stt.model:
                cfg.stt.revision = ""
            setattr(cfg.stt, attr, value)
        else:
            logger.warning("%s=%r ignored (options: %s)", var, raw, ", ".join(allowed))


def load_config(
    path: Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
    os_name: OSName | None = None,
    paths: AppPaths | None = None,
) -> Config:
    """Load effective configuration (precedence: legacy env vars > TOML > defaults)."""
    environ = os.environ if env is None else env
    target_os = os_name or current_os()
    app_paths = paths or resolve_paths(target_os)
    cfg = Config(os_name=target_os, paths=app_paths)
    file_path = path or app_paths.config_file
    if file_path.exists():
        try:
            data = tomllib.loads(file_path.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as exc:
            raise ConfigError(f"{file_path}: invalid TOML ({exc})") from exc
        _merge(cfg, data, "")
        cfg.source = file_path
    elif path is not None:
        raise ConfigError(f"{file_path}: file not found")
    _apply_legacy_env(cfg, environ)
    cfg.logging.level = cfg.logging.level.upper()
    return validate(cfg)


def init_config_file(paths: AppPaths, *, force: bool = False) -> Path:
    """Copy ``config.example.toml`` to the OS config directory."""
    target = paths.config_file
    if target.exists() and not force:
        raise ConfigError(f"{target}: already exists (use --force to overwrite)")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(EXAMPLE_CONFIG.read_text(encoding="utf-8"), encoding="utf-8")
    return target
