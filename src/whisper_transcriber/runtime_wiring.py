"""Dependency wiring helpers for :mod:`whisper_transcriber.runtime`."""

from __future__ import annotations

import importlib
import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from whisper_transcriber.config import Config
from whisper_transcriber.logging_setup import get_logger, redacted_exception
from whisper_transcriber.settings_controller import (
    SettingsController,
    cloud_status,
    make_cloud,
    make_local,
    save_updates,
)

log = get_logger("runtime")

CONFIRM_TIMEOUT_S = 60.0


@dataclass(slots=True)
class _CloudContext:
    tracker: Any
    models: list[str]
    on_event: Callable[[str, str], None]
    initial_llm: Any


def _wire_settings(
    cfg: Config,
    view: Any,
    controller: Any,
    quit_app: Any,
    cloud: _CloudContext,
) -> None:
    """Rewrite model menu and settings window."""
    list_input_devices = importlib.import_module(
        "whisper_transcriber.audio.devices"
    ).list_input_devices
    module_installed = importlib.import_module(
        "whisper_transcriber.desktop.doctor"
    ).module_installed
    list_gemini_models = importlib.import_module(
        "whisper_transcriber.llm.gemini"
    ).list_gemini_models
    selector_module = importlib.import_module("whisper_transcriber.llm.selector")

    def confirm_cloud() -> bool:  # Runs on the Tk thread (menu/window click).
        return bool(
            view.ask_yes_no(
                "Use Gemini for rewriting?",
                "The dictated text to be rewritten will be sent to the Google API.\n\n"
                "Do you want to use Gemini in this session?",
            )
        )

    def discover() -> list[str]:
        found = [str(model) for model in list_gemini_models(cfg)]
        cloud.models[:] = found
        return found

    selector = selector_module.RewriteSelector(
        cfg,
        controller,
        selector_module.SelectorServices(
            make_local=make_local,
            make_cloud=lambda trial: make_cloud(
                trial,
                tracker=cloud.tracker,
                models_provider=lambda: list(cloud.models),
                on_event=cloud.on_event,
            ),
            confirm_cloud=confirm_cloud,
            save=lambda updates: save_updates(cfg, updates),
            llama_installed=lambda: module_installed("llama_cpp"),
            cloud_status=lambda: cloud_status(cfg),
            initial=cloud.initial_llm,
            discover_gemini=discover,
            gguf_dirs=[cfg.paths.models_dir],
            quota_tracker=cloud.tracker,
        ),
    )
    SettingsController(
        cfg,
        view,
        controller,
        selector,
        quit_app=quit_app,
        microphones=list_input_devices,
        argv=sys.argv[1:],
        quota_tracker=cloud.tracker,
    ).attach()


def _build_ask(
    cfg: Config,
    llm: Any,
    view: Any,
    cloud_context: _CloudContext,
) -> Any:
    """Ask: router (local + Gemini if key is set) + Piper voice, if installed."""
    SoundDevicePlayer = importlib.import_module(
        "whisper_transcriber.audio.playback"
    ).SoundDevicePlayer
    build_gemini = importlib.import_module("whisper_transcriber.llm.gemini").build_gemini
    router_module = importlib.import_module("whisper_transcriber.llm.router")
    ask_module = importlib.import_module("whisper_transcriber.pipelines.ask")
    PiperTTS = importlib.import_module("whisper_transcriber.tts.piper_tts").PiperTTS

    cloud = build_gemini(
        cfg,
        tracker=cloud_context.tracker,
        models_provider=lambda: cloud_context.models,
        on_event=cloud_context.on_event,
    )  # Offline or no key: the SDK is not imported (RF-12).
    if llm is None and cloud is None:
        log.info("Ask unavailable: no local LLM or Gemini key")
        return None

    def confirm() -> bool:
        try:
            return bool(
                view.scheduler.call(
                    lambda: view.ask_yes_no(
                        "Send clipboard to Gemini?",
                        "This question uses the clipboard contents. Send to the cloud (Gemini "
                        "free tier, which may use data to improve products)?\n\n"
                        "No = answer using the local LLM.",
                    ),
                    timeout_s=CONFIRM_TIMEOUT_S,
                )
            )
        except Exception as exc:  # Keep cloud consent prompt failures inside this boundary.
            log.debug(
                "Cloud consent prompt failed (%s)",
                type(exc).__name__,
                exc_info=redacted_exception(exc),
            )
            return False

    router = router_module.LLMRouter(
        mode=cfg.ask.backend,
        local=llm,
        cloud=cloud,
        policy=router_module.RouterPolicy(
            offline=cfg.privacy.offline,
            cloud_clipboard=cfg.privacy.cloud_clipboard,
            block_secrets=cfg.privacy.block_secrets,
            cooldown_s=cfg.llm.gemini.cooldown_after_429_s,
            confirm=confirm,
        ),
    )
    tts = player = None
    if cfg.ask.speak:
        tts = PiperTTS(cfg.tts, cfg.voices_dir)
        if tts.available():
            player = SoundDevicePlayer(device=cfg.tts.output_device)
        else:
            log.info("voice %s not installed: text-only answers", cfg.tts.voice)
            tts = None
    return ask_module.AskPipeline(
        router=router,
        tts=tts,
        player=player,
        options=ask_module.AskOptions(
            use_clipboard=cfg.ask.use_clipboard,
            clipboard_max_chars=cfg.ask.clipboard_max_chars,
            max_tokens=cfg.ask.max_tokens,
            temperature=cfg.llm.local.temperature,
            speak=cfg.ask.speak,
        ),
    )


def _wire_view(view: Any, controller: Any, backends: Any, quit_app: Any) -> None:
    view.on_toggle = controller.toggle_from_popup
    view.on_dictate_shortcut = lambda: controller.trigger("dictate")
    view.on_cancel = lambda: controller.trigger("cancel")
    view.on_undo = controller.undo_rewrite
    view.on_copy = backends.clipboard.write
    view.on_close = quit_app

    def rewrite() -> None:
        if controller.llm is None:
            view.notify_status(
                "Rewrite unavailable: pick a model in the Model menu or install the llm extra",
                "error",
            )
        elif not controller.start_rewrite():
            view.notify_status("Nothing to rewrite right now", "info")

    view.on_rewrite = rewrite


def _hotkeys_in_process(cfg: Config, info: Any) -> bool:
    if info.os == "windows":
        return cfg.desktop.windows.hotkeys != "external"
    if info.os == "macos":
        return cfg.desktop.macos.hotkeys != "external"
    choice = cfg.desktop.linux.hotkeys
    return choice == "pynput" or (choice == "auto" and info.session == "x11")


def _tk_sequence(spec: Any) -> str:
    names = {"ctrl": "Control", "shift": "Shift", "alt": "Alt", "cmd": "Command"}
    mods = [names[m] for m in ("ctrl", "shift", "alt", "cmd") if m in spec.modifiers]
    return "<" + "-".join([*mods, spec.key]) + ">"
