"""Configuration dataclasses, constants, and ``ConfigError``."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from whisper_transcriber.paths import AppPaths, OSName, current_os, resolve_paths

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

    # ------------------------------------------------------------------ effective paths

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
        return self.effective_paste_combo_for(self.os_name)

    def effective_paste_combo_for(self, os_name: str) -> str:
        if self.output.paste_combo != "auto":
            return self.output.paste_combo
        return "cmd+v" if os_name == "macos" else "ctrl+v"

    def as_dict(self) -> dict[str, Any]:
        data = dataclasses.asdict(self)
        data["paths"] = self.paths.as_dict()
        data["source"] = str(self.source) if self.source else None
        return data
