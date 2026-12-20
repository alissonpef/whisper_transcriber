"""Settings window logic without Tk (testable): hotkey capture and config diffing."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from whisper_transcriber.catalog import LlmChoice, SttModel
from whisper_transcriber.config import Config
from whisper_transcriber.desktop.hotkey_spec import HotkeyError, parse_hotkey

_MODIFIER_KEYSYMS = {
    "Control_L": "ctrl",
    "Control_R": "ctrl",
    "Shift_L": "shift",
    "Shift_R": "shift",
    "Alt_L": "alt",
    "Alt_R": "alt",
    "Meta_L": "alt",
    "Meta_R": "alt",
    "Super_L": "cmd",
    "Super_R": "cmd",
    "Command": "cmd",
}
_KEYSYM_NAMES = {"Return": "enter", "KP_Enter": "enter", "Tab": "tab", "space": "space"}


@dataclass(frozen=True, slots=True)
class SettingsChoices:
    """Options discovered for a settings window."""

    stt_models: Sequence[SttModel]
    llm_choices: Sequence[LlmChoice]
    current_choice_id: str
    microphones: Sequence[str] = ()
    gemini_quota: Mapping[str, Any] | None = None


class HotkeyCapture:
    """Accumulate modifiers and return the canonical hotkey when a final key is pressed.

    ``press``/``release`` receive the Tk event ``keysym``. ``press`` returns ``None`` while
    only modifiers are held, the hotkey (``"ctrl+shift+space"``) when valid, or raises
    :class:`HotkeyError` with an explanation (e.g., missing modifier).
    """

    def __init__(self, os_name: str = "linux") -> None:
        self.os_name = os_name
        self.held: set[str] = set()

    def release(self, keysym: str) -> None:
        mod = _MODIFIER_KEYSYMS.get(keysym)
        if mod:
            self.held.discard(mod)

    def press(self, keysym: str) -> str | None:
        mod = _MODIFIER_KEYSYMS.get(keysym)
        if mod:
            self.held.add(mod)
            return None
        key = _KEYSYM_NAMES.get(keysym) or keysym.lower()
        text = "+".join([*(m for m in ("ctrl", "shift", "alt", "cmd") if m in self.held), key])
        return parse_hotkey(text, os_name=self.os_name).canonical


@dataclass(slots=True)
class SettingsValues:
    """Values shown/edited in the form. All fields optional: ``None`` = leave unchanged."""

    stt_model: str
    stt_device: str
    rewrite_choice: LlmChoice | None
    ask_backend: str
    ask_speak: bool
    output_mode: str
    audio_device: str = ""  # Empty selects the system default.
    gemini_auto_rotate: bool = True
    hotkeys: dict[str, str] = field(default_factory=dict)  # dictate, ask, ask_clipboard, cancel

    @classmethod
    def from_config(cls, cfg: Config, rewrite_choice: LlmChoice | None = None) -> SettingsValues:
        return cls(
            stt_model=cfg.stt.model,
            stt_device=cfg.stt.device,
            rewrite_choice=rewrite_choice,
            ask_backend=cfg.ask.backend,
            ask_speak=cfg.ask.speak,
            output_mode=cfg.output.mode,
            audio_device=cfg.audio.input_device,
            gemini_auto_rotate=cfg.llm.gemini.auto_rotate,
            hotkeys={
                "dictate": cfg.hotkeys.dictate,
                "ask": cfg.hotkeys.ask,
                "ask_clipboard": cfg.hotkeys.ask_clipboard,
                "cancel": cfg.hotkeys.cancel,
            },
        )


def validate_hotkeys(hotkeys: dict[str, str], os_name: str) -> str | None:
    """Error message, or ``None`` if all hotkeys are valid and distinct."""
    seen: dict[str, str] = {}
    for name, text in hotkeys.items():
        if not text.strip():
            if name == "cancel":
                continue  # Empty = Esc only in the popup.
            return f"hotkey '{name}' cannot be empty"
        try:
            canonical = parse_hotkey(text, os_name=os_name).canonical
        except HotkeyError as exc:
            return f"hotkey '{name}': {exc}"
        if canonical in seen:
            return f"hotkeys '{seen[canonical]}' and '{name}' are identical"
        seen[canonical] = name
    return None


def config_updates(cfg: Config, values: SettingsValues) -> dict[str, dict[str, Any]]:
    """Only what changed relative to the current config, in ``update_config_file`` format."""
    updates: dict[str, dict[str, Any]] = {}

    def put(section: str, key: str, new: Any, old: Any) -> None:
        if new != old:
            updates.setdefault(section, {})[key] = new

    put("stt", "model", values.stt_model, cfg.stt.model)
    if values.stt_model != cfg.stt.model:
        put("stt", "revision", "", cfg.stt.revision)
    put("stt", "device", values.stt_device, cfg.stt.device)
    put("ask", "backend", values.ask_backend, cfg.ask.backend)
    put("ask", "speak", values.ask_speak, cfg.ask.speak)
    put("output", "mode", values.output_mode, cfg.output.mode)
    put("audio", "input_device", values.audio_device, cfg.audio.input_device)
    put("llm.gemini", "auto_rotate", values.gemini_auto_rotate, cfg.llm.gemini.auto_rotate)
    for key, text in values.hotkeys.items():
        put("hotkeys", key, text.strip(), getattr(cfg.hotkeys, key))
    choice = values.rewrite_choice
    if choice is not None:
        if choice.kind == "gemini":
            put("rewrite", "backend", "gemini", cfg.rewrite.backend)
            put("llm.gemini", "model", choice.gemini_model, cfg.llm.gemini.model)
        else:
            put("rewrite", "backend", "local", cfg.rewrite.backend)
            if choice.model_path:
                put("llm.local", "model_path", choice.model_path, cfg.llm.local.model_path)
            else:
                put("llm.local", "repo_id", choice.repo_id, cfg.llm.local.repo_id)
                if choice.repo_id != cfg.llm.local.repo_id:
                    put("llm.local", "revision", "", cfg.llm.local.revision)
                put("llm.local", "filename", choice.filename, cfg.llm.local.filename)
                put("llm.local", "model_path", "", cfg.llm.local.model_path)
    return updates
