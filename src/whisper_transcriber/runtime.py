"""``wt run``: wires up the app (config, logs, IPC, desktop, models, popup) and runs Tk.

The single-instance check runs before any heavy imports: a second instance forwards
``show`` (or ``dictate`` with ``--record``) to the first and exits with 0 (RF-32).
"""

from __future__ import annotations

import importlib
import os
import sqlite3
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from whisper_transcriber.config import ICON_PATH, Config, load_config
from whisper_transcriber.ipc import (
    AlreadyRunning,
    AppNotRunning,
    install_signal_handlers,
    remove_runtime_files,
    send_action,
    start_server,
    write_pid_file,
)
from whisper_transcriber.logging_setup import (
    get_logger,
    migrate_legacy_log,
    setup_logging,
)
from whisper_transcriber.paths import legacy_log_file
from whisper_transcriber.runtime_wiring import (
    CONFIRM_TIMEOUT_S,
    _build_ask,
    _CloudContext,
    _hotkeys_in_process,
    _tk_sequence,
    _wire_settings,
    _wire_view,
)
from whisper_transcriber.settings_controller import initial_rewrite_llm

log = get_logger("runtime")

# Global shortcuts (RF-01, RF-15, RF-17): dictate, ask, ask with clipboard, cancel.
HOTKEY_ACTIONS = ("dictate", "ask", "ask-clipboard", "cancel")

__all__ = [
    "CONFIRM_TIMEOUT_S",
    "HOTKEY_ACTIONS",
    "_CloudContext",
    "_build_ask",
    "_hotkeys_in_process",
    "_tk_sequence",
    "_wire_settings",
    "_wire_view",
    "prepare_environment",
    "run_app",
]


@dataclass(slots=True)
class _Session:
    cfg: Config
    view: Any
    backends: Any
    history: Any
    controller: Any
    stt: Any
    quit_app: Callable[[], None]


class _IpcRouter:
    """Handles IPC before and after the controller exists."""

    def __init__(self) -> None:
        self.trigger: Callable[[str], str] | None = None
        self.pending: list[str] = []
        self._lock = threading.Lock()

    def __call__(self, message: dict[str, Any]) -> dict[str, Any]:
        action = str(message.get("action", ""))
        with self._lock:
            trigger = self.trigger
            if trigger is None:
                if action != "ping":
                    self.pending.append(action)
                return {"ok": True, "state": "LOADING"}
        try:
            return {"ok": True, "state": trigger(action)}
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}

    def attach(self, trigger: Callable[[str], str]) -> None:
        with self._lock:
            self.trigger = trigger
            pending, self.pending = self.pending, []
        for action in pending:
            trigger(action)


def prepare_environment(cfg: Config) -> None:
    if cfg.privacy.offline:
        # Set this before importing huggingface_hub or faster_whisper (RF-12).
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        constants: Any = sys.modules.get("huggingface_hub.constants")
        if constants is not None:
            constants.HF_HUB_OFFLINE = True
            constants.HF_HUB_DISABLE_TELEMETRY = True


def run_app(
    *, tray: bool = False, record: bool = False, offline: bool = False, cfg: Config | None = None
) -> int:
    cfg = cfg or load_config()
    if offline:
        cfg.privacy.offline = True
    prepare_environment(cfg)
    cfg.paths.ensure()
    setup_logging(cfg.log_dir, level=cfg.logging.level, log_text=cfg.logging.log_text)
    if cfg.os_name == "linux":
        moved = migrate_legacy_log(legacy_log_file(), cfg.log_dir)
        if moved is not None:
            log.info("v1 log moved to %s", moved)

    router = _IpcRouter()
    try:
        server = start_server(cfg.paths, router, os_name=cfg.os_name)
    except AlreadyRunning:
        action = "dictate" if record else "show"
        try:
            send_action(action, paths=cfg.paths)
        except (AppNotRunning, TimeoutError) as exc:
            log.warning("other instance did not respond: %s", exc)
            return 1
        log.info("another instance is already running; forwarded '%s'", action)
        return 0
    try:
        return _run(cfg, router, tray=tray, record=record)
    finally:
        server.close()
        remove_runtime_files(cfg.paths)


def _open_history(cfg: Config) -> Any:
    store = importlib.import_module("whisper_transcriber.history.store")
    try:
        return store.open_store(cfg)
    except (store.HistoryError, OSError, sqlite3.Error) as exc:
        log.warning("history unavailable: %s", exc)
        return None


def _create_pipeline(cfg: Config, view: Any, backends: Any) -> tuple[Any, Any]:
    capture_module = importlib.import_module("whisper_transcriber.audio.capture")
    stt_module = importlib.import_module("whisper_transcriber.stt.faster_whisper_stt")
    dictation_module = importlib.import_module("whisper_transcriber.pipelines.dictation")
    glossary_module = importlib.import_module("whisper_transcriber.stt.glossary")

    def stt_fallback(_reason: str) -> None:
        backends.notifier.notify("GPU unavailable", "Transcribing on CPU (slower).")

    stt = stt_module.FasterWhisperSTT(
        cfg.stt,
        language=cfg.app.language,
        os_name=cfg.os_name,
        offline=cfg.privacy.offline,
        on_fallback=stt_fallback,
    )
    capture = capture_module.SoundDeviceCapture(
        settings=capture_module.CaptureSettings(
            sample_rate=cfg.audio.sample_rate,
            block_size=cfg.audio.block_size,
            device=cfg.audio.input_device,
            host_api=cfg.audio.host_api,
        ),
        on_level=view.set_level,
    )
    pipeline = dictation_module.DictationPipeline(
        cfg,
        stt=stt,
        capture=capture,
        hooks=dictation_module.DictationHooks(
            glossary_watcher=glossary_module.GlossaryWatcher(cfg.glossary_file)
        ),
    )
    return stt, pipeline


def _prepare_cloud(cfg: Config, view: Any) -> _CloudContext:
    quota_module = importlib.import_module("whisper_transcriber.llm.quota")
    tracker = quota_module.GeminiQuotaTracker(
        cfg.paths.data_dir / "gemini_quota.json",
        cooldown_s=float(cfg.llm.gemini.cooldown_after_429_s),
    )
    models: list[str] = []

    def on_event(kind: str, message: str) -> None:
        tone = "error" if kind == "exhausted" else "processing"
        view.scheduler(lambda: view.notify_status(message, tone))

    llm = initial_rewrite_llm(
        cfg, tracker=tracker, models_provider=lambda: models, on_event=on_event
    )
    return _CloudContext(tracker, models, on_event, llm)


def _start_hotkeys(session: _Session) -> None:
    bindings = {a: c for a, c in session.cfg.hotkeys.bindings().items() if a in HOTKEY_ACTIONS}
    errors = session.backends.hotkeys.start(bindings, session.controller.trigger)
    for error in errors:
        log.warning("hotkey: %s", error)
        session.backends.notifier.notify("Hotkey unavailable", error)
    if session.cfg.os_name != "windows" and install_signal_handlers(session.controller.trigger):
        write_pid_file(session.cfg.paths)


def _start_tray(session: _Session) -> Any:
    tray_module = importlib.import_module("whisper_transcriber.ui.tray")
    view, controller, backends, history = (
        session.view,
        session.controller,
        session.backends,
        session.history,
    )

    def open_history() -> None:
        if history is None:
            view.notify_status("History unavailable (see `wt doctor`)", "error")
            return
        view.show_history(history, backends.clipboard.write)

    def set_incognito(enabled: bool) -> None:
        controller.set_incognito(enabled)
        view.notify_status("Incognito: on" if enabled else "Incognito: off", "info")

    view.on_history = open_history
    if not tray_module.tray_supported(session.cfg.os_name):
        return None
    icon = tray_module.TrayIcon(
        on_toggle=lambda: view.scheduler(view.toggle_visibility),
        on_quit=lambda: view.scheduler(session.quit_app),
        on_history=lambda: view.scheduler(open_history),
        on_incognito=lambda on: view.scheduler(lambda: set_incognito(on)),
    )
    try:
        icon.start(ICON_PATH)
        attach = getattr(backends.notifier, "attach", None)
        if callable(attach):
            attach(icon.notify)
    except BaseException:
        icon.stop()
        raise
    return icon


def _run_view(session: _Session, info: Any, *, tray: bool, record: bool) -> None:
    view, stt, controller = session.view, session.stt, session.controller

    def loaded(_old: Any, new: Any) -> None:
        if new.value == "IDLE" and stt.loaded:
            rt = stt.runtime
            view.set_meta(f"model: {rt.model} · PT-BR · {rt.device.upper()} ({rt.compute_type})")

    controller.machine.subscribe(loaded)
    if record:
        controller.pending_record = True
    if tray and not record:
        view.root.after(0, view.root.withdraw)
    if session.cfg.app.preload or record:
        controller.load()
    log.info("app ready (%s, %s)", info.os, info.session)
    view.run()


def _create_view(cfg: Config, info: Any) -> tuple[Any, Any]:
    select_backends = importlib.import_module("whisper_transcriber.desktop.factory").select_backends
    parse_hotkey = importlib.import_module("whisper_transcriber.desktop.hotkey_spec").parse_hotkey
    PopupWindow = importlib.import_module("whisper_transcriber.ui.popup_window").PopupWindow
    dictate_spec = parse_hotkey(cfg.hotkeys.dictate, os_name=cfg.os_name)
    label = " + ".join(part.capitalize() for part in dictate_spec.canonical.split("+"))
    hotkey_in_process = _hotkeys_in_process(cfg, info)
    tk_binding = None if hotkey_in_process else _tk_sequence(dictate_spec)
    view = PopupWindow(hotkey_label=label, tk_hotkey=tk_binding)
    backends = select_backends(cfg, info, popup=view)
    for note in backends.notes:
        log.info("desktop: %s", note)
    return view, backends


def _setup_session(cfg: Config, router: _IpcRouter) -> tuple[_Session, Any]:
    # Keep heavy imports off the trigger and doctor paths.
    app_module = importlib.import_module("whisper_transcriber.app")
    detect_platform = importlib.import_module("whisper_transcriber.desktop.session").detect_platform
    info = detect_platform()
    backends = None
    history = _open_history(cfg)
    try:
        view, backends = _create_view(cfg, info)
        stt, pipeline = _create_pipeline(cfg, view, backends)
        cloud_context = _prepare_cloud(cfg, view)
        llm = cloud_context.initial_llm
        ask = (
            _build_ask(
                cfg,
                llm if cfg.rewrite.backend == "local" else None,
                view,
                cloud_context,
            )
            if (cfg.ask.enabled)
            else None
        )

        def quit_app() -> None:
            controller.shutdown()
            view.destroy()

        controller = app_module.AppController(
            pipeline=pipeline,
            injector=backends.injector,
            view=view,
            schedule=view.scheduler,
            services=app_module.AppServices(
                llm=llm,
                history=history,
                ask=ask,
                clipboard=backends.clipboard,
                on_quit=quit_app,
                session_info={"os": cfg.os_name, "hotkeys": backends.hotkeys.name},
            ),
        )
        _wire_view(view, controller, backends, quit_app)
        _wire_settings(
            cfg,
            view,
            controller,
            quit_app,
            cloud_context,
        )
        router.attach(controller.trigger)

        return _Session(cfg, view, backends, history, controller, stt, quit_app), info
    except BaseException:
        if backends is not None:
            backends.hotkeys.stop()
        if history is not None:
            history.close()
        raise


def _run(cfg: Config, router: _IpcRouter, *, tray: bool, record: bool) -> int:
    session, info = _setup_session(cfg, router)
    tray_icon = None
    try:
        _start_hotkeys(session)
        tray_icon = _start_tray(session)
        _run_view(session, info, tray=tray, record=record)
        return 0
    finally:
        session.backends.hotkeys.stop()
        if tray_icon is not None:
            tray_icon.stop()
        if session.history is not None:
            session.history.close()
