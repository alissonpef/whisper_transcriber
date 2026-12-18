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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from whisper_transcriber.desktop.hotkey_spec import HotkeyError, parse_hotkey
from whisper_transcriber.paths import AppPaths, OSName, current_os, resolve_paths

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
_PACKAGE_DATA = Path(__file__).resolve().parent / "_data"  # wheel instalado (force-include)


def _resource(installed: str, checkout: Path) -> Path:
    candidate = _PACKAGE_DATA / installed
    return candidate if candidate.is_file() else checkout


ICON_PATH = _PACKAGE_DATA / "icon.png"
EXAMPLE_CONFIG = _resource("config.example.toml", REPO_ROOT / "configs" / "config.example.toml")
EXAMPLE_GLOSSARY = _resource("hotwords.example.txt", REPO_ROOT / "configs" / "hotwords.example.txt")

STT_MODELS = (
    "tiny",
    "base",
    "small",
    "medium",
    "large-v3",
    "large-v3-turbo",
    "turbo",
    "distil-large-v3",
)
STT_DEVICES = ("auto", "cuda", "cpu", "mps")
AUDIO_SAMPLE_RATE_HZ = 16_000
AUDIO_BLOCK_SAMPLES = 512
COMPUTE_TYPES = ("auto", "float16", "int8_float16", "int8", "float32")
OUTPUT_MODES = ("paste", "clipboard", "none")
PASTE_COMBOS = ("auto", "ctrl+v", "ctrl+shift+v", "shift+insert", "cmd+v")
HOST_APIS = ("auto", "wasapi", "mme", "directsound", "coreaudio", "alsa", "pulse")
LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")


class ConfigError(ValueError):
    """Invalid configuration; the message starts with the key path."""


@dataclass(slots=True)
class AppSection:
    preload: bool = True
    start_in_tray: bool = True
    language: str = "pt"


@dataclass(slots=True)
class AudioSection:
    input_device: str = ""
    host_api: str = "auto"
    sample_rate: int = AUDIO_SAMPLE_RATE_HZ
    block_size: int = AUDIO_BLOCK_SAMPLES
    tail_grace_ms: int = 250
    endpoint_silence_ms: int = 700
    max_segment_s: float = 25.0
    min_speech_ms: int = 250
    vad_threshold: float = 0.5
    energy_gate_dbfs: float = -50.0


@dataclass(slots=True)
class SttSection:
    model: str = "small"
    revision: str = ""
    device: str = "auto"
    compute_type: str = "auto"
    cpu_fallback: bool = True
    cuda_dll_dirs: list[str] = field(default_factory=list)
    beam_size: int = 5
    style_prompt: str = (
        "Transcrição em português do Brasil, com pontuação correta e termos técnicos em inglês."
    )
    context_tail_words: int = 30
    glossary_path: str = ""
    glossary_token_budget: int = 120
    hallucination_blocklist: list[str] = field(
        default_factory=lambda: [
            "Legendas pela comunidade Amara.org",
            "Obrigado por assistir",
            "Inscreva-se no canal",
        ]
    )


@dataclass(slots=True)
class OutputSection:
    mode: str = "paste"
    paste_combo: str = "auto"
    terminal_paste_combo: str = "ctrl+shift+v"
    terminal_classes: list[str] = field(
        default_factory=lambda: [
            "gnome-terminal",
            "kitty",
            "alacritty",
            "konsole",
            "wezterm",
            "xterm",
            "tilix",
        ]
    )
    restore_clipboard: bool = True
    restore_delay_ms: int = 400
    focus_settle_ms: int = 120
    private_clipboard: bool = True


@dataclass(slots=True)
class DesktopLinux:
    injector: str = "auto"
    clipboard: str = "auto"
    hotkeys: str = "auto"
    notifier: str = "notify-send"


@dataclass(slots=True)
class DesktopWindows:
    injector: str = "auto"
    clipboard: str = "auto"
    hotkeys: str = "auto"
    skip_paste_when_elevated_target: bool = True


@dataclass(slots=True)
class DesktopMacos:
    injector: str = "auto"
    clipboard: str = "auto"
    hotkeys: str = "auto"
    tray: bool = False


@dataclass(slots=True)
class DesktopSection:
    linux: DesktopLinux = field(default_factory=DesktopLinux)
    windows: DesktopWindows = field(default_factory=DesktopWindows)
    macos: DesktopMacos = field(default_factory=DesktopMacos)


@dataclass(slots=True)
class LlmLocal:
    enabled: bool = True
    repo_id: str = "unsloth/Qwen3.5-2B-GGUF"
    filename: str = "Qwen3.5-2B-Q4_K_M.gguf"
    revision: str = ""
    model_path: str = ""
    n_gpu_layers: int = -1
    n_ctx: int = 4096
    temperature: float = 0.3
    unload_after_s: int = 600


@dataclass(slots=True)
class LlmGemini:
    enabled: bool = True
    model: str = "gemini-3.5-flash-lite"
    fallback_model: str = "gemini-3.1-flash-lite"
    api_key_env: str = "GEMINI_API_KEY"
    timeout_s: int = 20
    cooldown_after_429_s: int = 60
    auto_rotate: bool = True


@dataclass(slots=True)
class LlmSection:
    local: LlmLocal = field(default_factory=LlmLocal)
    gemini: LlmGemini = field(default_factory=LlmGemini)


@dataclass(slots=True)
class RewriteSection:
    backend: str = "local"  # Model settings come from [llm.local] or [llm.gemini].


@dataclass(slots=True)
class AskSection:
    enabled: bool = True
    backend: str = "auto"
    use_clipboard: str = "hotkey"
    clipboard_max_chars: int = 6000
    max_tokens: int = 300
    speak: bool = True


@dataclass(slots=True)
class TtsSection:
    engine: str = "piper"
    voice: str = "pt_BR-faber-medium"
    voices_dir: str = ""
    length_scale: float = 1.0
    use_cuda: bool = False
    output_device: str = ""
    download_timeout_s: int = 300


@dataclass(slots=True)
class HistorySection:
    enabled: bool = True
    path: str = ""
    retention_days: int = 0
    store_raw_text: bool = True
    store_context_excerpt: bool = True


@dataclass(slots=True)
class PrivacySection:
    offline: bool = False
    cloud_clipboard: str = "never"
    block_secrets: bool = True


@dataclass(slots=True)
class HotkeysSection:
    dictate: str = "ctrl+alt+space"
    ask: str = "ctrl+alt+p"
    ask_clipboard: str = "ctrl+alt+c"
    cancel: str = ""

    def bindings(self) -> dict[str, str]:
        """Action -> canonical combo (only defined ones)."""
        actions = {
            "dictate": self.dictate,
            "ask": self.ask,
            "ask-clipboard": self.ask_clipboard,
            "cancel": self.cancel,
        }
        return {action: combo for action, combo in actions.items() if combo}


@dataclass(slots=True)
class LoggingSection:
    level: str = "INFO"
    dir: str = ""
    log_text: bool = False


@dataclass(slots=True)
class Config:
    app: AppSection = field(default_factory=AppSection)
    audio: AudioSection = field(default_factory=AudioSection)
    stt: SttSection = field(default_factory=SttSection)
    output: OutputSection = field(default_factory=OutputSection)
    desktop: DesktopSection = field(default_factory=DesktopSection)
    llm: LlmSection = field(default_factory=LlmSection)
    ask: AskSection = field(default_factory=AskSection)
    rewrite: RewriteSection = field(default_factory=RewriteSection)
    tts: TtsSection = field(default_factory=TtsSection)
    history: HistorySection = field(default_factory=HistorySection)
    privacy: PrivacySection = field(default_factory=PrivacySection)
    hotkeys: HotkeysSection = field(default_factory=HotkeysSection)
    logging: LoggingSection = field(default_factory=LoggingSection)
    os_name: OSName = field(default_factory=current_os)
    paths: AppPaths = field(default_factory=resolve_paths)
    source: Path | None = None

    # ------------------------------------------------------------------ caminhos efetivos

    def expand(self, value: str, default: Path) -> Path:
        """Resolve ``~`` and ``{config_dir}``/``{data_dir}``/``{log_dir}`` placeholders."""
        if not value.strip():
            return default
        expanded = value.format(
            config_dir=self.paths.config_dir,
            data_dir=self.paths.data_dir,
            log_dir=self.paths.log_dir,
        )
        return Path(expanded).expanduser()

    @property
    def glossary_file(self) -> Path:
        return self.expand(self.stt.glossary_path, self.paths.glossary_file)

    @property
    def history_file(self) -> Path:
        return self.expand(self.history.path, self.paths.history_db)

    @property
    def voices_dir(self) -> Path:
        return self.expand(self.tts.voices_dir, self.paths.voices_dir)

    @property
    def log_dir(self) -> Path:
        return self.expand(self.logging.dir, self.paths.log_dir)

    @property
    def effective_paste_combo(self) -> str:
        if self.output.paste_combo != "auto":
            return self.output.paste_combo
        return "cmd+v" if self.os_name == "macos" else "ctrl+v"

    def as_dict(self) -> dict[str, Any]:
        data = dataclasses.asdict(self)
        data["paths"] = self.paths.as_dict()
        data["source"] = str(self.source) if self.source else None
        return data


# ---------------------------------------------------------------------------- carga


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
