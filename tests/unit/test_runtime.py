"""Unit tests for the composition root in ``whisper_transcriber.runtime``."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from whisper_transcriber import runtime
from whisper_transcriber.config import Config
from whisper_transcriber.ipc import AlreadyRunning, AppNotRunning
from whisper_transcriber.paths import AppPaths


def _make_paths(tmp_path: Path) -> AppPaths:
    return AppPaths(
        config_dir=tmp_path / "cfg",
        data_dir=tmp_path / "data",
        log_dir=tmp_path / "log",
        runtime_dir=tmp_path / "run",
    )


def _make_cfg(tmp_path: Path) -> Config:
    return Config(paths=_make_paths(tmp_path), os_name="linux")


class _FakeScheduler:
    def __init__(self) -> None:
        self.scheduled: list[Any] = []

    def __call__(self, fn: Any) -> None:
        self.scheduled.append(fn)
        fn()

    def call(self, fn: Any, *, timeout_s: float = 0.0) -> Any:
        _ = timeout_s
        return fn()


class _FakeView:
    def __init__(self) -> None:
        self.scheduler = _FakeScheduler()
        self.statuses: list[tuple[str, str]] = []
        self.metas: list[str] = []
        self.levels: list[float] = []
        self.history_shown = False
        self.toggled = False
        self.destroyed = False
        self.ran = False
        self.ask_answer = True
        self.root = SimpleNamespace(
            after_calls=[],
            after=lambda ms, fn: self.root.after_calls.append((ms, fn)),
            withdraw=lambda: None,
        )
        self.on_toggle: Any = None
        self.on_dictate_shortcut: Any = None
        self.on_cancel: Any = None
        self.on_undo: Any = None
        self.on_copy: Any = None
        self.on_close: Any = None
        self.on_rewrite: Any = None
        self.on_history: Any = None

    def set_level(self, level: float) -> None:
        self.levels.append(level)

    def notify_status(self, message: str, tone: str) -> None:
        self.statuses.append((message, tone))

    def set_meta(self, meta: str) -> None:
        self.metas.append(meta)

    def show_history(self, _history: Any, _write_cb: Any) -> None:
        self.history_shown = True

    def toggle_visibility(self) -> None:
        self.toggled = True

    def ask_yes_no(self, _title: str, _msg: str) -> bool:
        return self.ask_answer

    def run(self) -> None:
        self.ran = True

    def destroy(self) -> None:
        self.destroyed = True


class _FakeController:
    def __init__(self) -> None:
        self.triggers: list[str] = []
        self.incognito: list[bool] = []
        self.loaded = False
        self.pending_record = False
        self.llm: Any = None
        self.rewrite_ok = True
        self.shutdown_called = False
        self.subscribers: list[Any] = []
        self.machine = SimpleNamespace(subscribe=self.subscribers.append)

    def trigger(self, action: str) -> str:
        if action == "bad":
            raise ValueError("unknown action")
        self.triggers.append(action)
        return "RECORDING"

    def set_incognito(self, enabled: bool) -> None:
        self.incognito.append(enabled)

    def load(self) -> None:
        self.loaded = True

    def toggle_from_popup(self) -> None:
        pass

    def undo_rewrite(self) -> None:
        pass

    def start_rewrite(self) -> bool:
        return self.rewrite_ok

    def shutdown(self) -> None:
        self.shutdown_called = True


class _FakeBackends:
    def __init__(self) -> None:
        self.notifications: list[tuple[str, str]] = []
        self.hotkey_errors: list[str] = []
        self.started_bindings: dict[str, str] | None = None
        self.stopped = False
        self.copied: list[str] = []
        self.attached_notify: Any = None
        self.notes = ["note-a"]
        self.notifier = SimpleNamespace(
            notify=lambda t, m: self.notifications.append((t, m)),
            attach=lambda fn: setattr(self, "attached_notify", fn),
        )
        self.hotkeys = SimpleNamespace(
            name="fake-hk",
            start=self._start,
            stop=self._stop,
        )
        self.clipboard = SimpleNamespace(write=lambda text: self.copied.append(text) or True)
        self.injector = SimpleNamespace()

    def _start(self, bindings: dict[str, str], _cb: Any) -> list[str]:
        self.started_bindings = bindings
        return list(self.hotkey_errors)

    def _stop(self) -> None:
        self.stopped = True


def test_ipc_router_queues_before_attach_and_dispatches_after() -> None:
    router = runtime._IpcRouter()
    assert router({"action": "ping"}) == {"ok": True, "state": "LOADING"}
    assert router({"action": "dictate"}) == {"ok": True, "state": "LOADING"}
    assert router.pending == ["dictate"]

    seen: list[str] = []

    def trigger(action: str) -> str:
        if action == "bad":
            raise ValueError("nope")
        seen.append(action)
        return "IDLE"

    router.attach(trigger)
    assert seen == ["dictate"]
    assert router.pending == []
    assert router({"action": "ask"}) == {"ok": True, "state": "IDLE"}
    assert router({"action": "bad"}) == {"ok": False, "error": "nope"}


def test_prepare_environment_sets_hf_offline_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("HF_HUB_DISABLE_TELEMETRY", raising=False)
    cfg = _make_cfg(tmp_path)
    cfg.privacy.offline = True
    runtime.prepare_environment(cfg)
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert os.environ["HF_HUB_DISABLE_TELEMETRY"] == "1"


def test_run_app_forwards_when_already_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_cfg(tmp_path)
    sent: list[str] = []

    def fake_start_server(*_a: Any, **_kw: Any) -> Any:
        raise AlreadyRunning("busy")

    monkeypatch.setattr(runtime, "start_server", fake_start_server)
    monkeypatch.setattr(runtime, "send_action", lambda action, **_kw: sent.append(action))

    assert runtime.run_app(cfg=cfg, record=False) == 0
    assert runtime.run_app(cfg=cfg, record=True, offline=True) == 0
    assert sent == ["show", "dictate"]
    assert cfg.privacy.offline is True

    def fail_send(*_a: Any, **_kw: Any) -> None:
        raise AppNotRunning("gone")

    monkeypatch.setattr(runtime, "send_action", fail_send)
    assert runtime.run_app(cfg=cfg) == 1


def test_run_app_runs_and_cleans_up_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _make_cfg(tmp_path)
    closed = False
    removed = False

    class FakeServer:
        def close(self) -> None:
            nonlocal closed
            closed = True

    monkeypatch.setattr(runtime, "migrate_legacy_log", lambda *_a: Path("moved.log"))
    monkeypatch.setattr(runtime, "start_server", lambda *_a, **_kw: FakeServer())
    monkeypatch.setattr(runtime, "_run", lambda *_a, **_kw: 42)
    monkeypatch.setattr(
        runtime,
        "remove_runtime_files",
        lambda _p: nonlocal_set(),
    )

    def nonlocal_set() -> None:
        nonlocal removed
        removed = True

    assert runtime.run_app(cfg=cfg, tray=True, record=True) == 42
    assert closed and removed


def test_open_history_returns_none_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_cfg(tmp_path)
    fake_store = SimpleNamespace(
        HistoryError=RuntimeError,
        open_store=lambda _c: (_ for _ in ()).throw(sqlite3.OperationalError("locked")),
    )
    monkeypatch.setattr(runtime.importlib, "import_module", lambda _name: fake_store)
    assert runtime._open_history(cfg) is None


def test_prepare_cloud_and_wire_view(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _make_cfg(tmp_path)
    view = _FakeView()
    monkeypatch.setattr(runtime, "initial_rewrite_llm", lambda *_a, **_kw: "llm-init")
    ctx = runtime._prepare_cloud(cfg, view)
    assert ctx.initial_llm == "llm-init"
    ctx.on_event("exhausted", "quota done")
    ctx.on_event("retry", "retrying")
    assert view.statuses == [("quota done", "error"), ("retrying", "processing")]

    ctrl = _FakeController()
    backends = _FakeBackends()
    runtime._wire_view(view, ctrl, backends, lambda: None)
    view.on_dictate_shortcut()
    view.on_cancel()
    assert ctrl.triggers == ["dictate", "cancel"]
    view.on_rewrite()
    assert "Rewrite unavailable" in view.statuses[-1][0]
    ctrl.llm = object()
    ctrl.rewrite_ok = False
    view.on_rewrite()
    assert view.statuses[-1] == ("Nothing to rewrite right now", "info")


def _make_runtime_session(tmp_path: Path) -> tuple[Any, _FakeView, _FakeController, _FakeBackends]:
    cfg = _make_cfg(tmp_path)
    view = _FakeView()
    ctrl = _FakeController()
    backends = _FakeBackends()
    backends.hotkey_errors = ["grab failed"]
    history = SimpleNamespace(close=lambda: None)
    stt = SimpleNamespace(
        loaded=True,
        runtime=SimpleNamespace(model="small", device="cpu", compute_type="int8"),
    )
    session = runtime._Session(cfg, view, backends, history, ctrl, stt, lambda: None)
    return session, view, ctrl, backends


def test_start_hotkeys_and_run_view(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    session, view, ctrl, backends = _make_runtime_session(tmp_path)
    pids: list[AppPaths] = []
    monkeypatch.setattr(runtime, "install_signal_handlers", lambda _cb: ["SIGUSR1"])
    monkeypatch.setattr(runtime, "write_pid_file", pids.append)
    runtime._start_hotkeys(session)
    assert backends.notifications == [("Hotkey unavailable", "grab failed")]
    assert pids == [session.cfg.paths]

    session.cfg.app.preload = True
    runtime._run_view(session, SimpleNamespace(os="linux", session="x11"), tray=True, record=False)
    assert ctrl.loaded and view.ran and len(view.root.after_calls) == 1
    ctrl.subscribers[0](None, SimpleNamespace(value="IDLE"))
    assert view.metas == ["model: small · PT-BR · CPU (int8)"]


def test_start_tray_callbacks_and_fallbacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session, view, ctrl, backends = _make_runtime_session(tmp_path)
    started_icons: list[Any] = []

    class FakeTray:
        def __init__(self, **kw: Any) -> None:
            self.kw = kw
            self.stopped = False
            self.notified: list[tuple[str, str]] = []

        def start(self, _icon_path: Any) -> None:
            started_icons.append(self)

        def stop(self) -> None:
            self.stopped = True

        def notify(self, title: str, msg: str) -> None:
            self.notified.append((title, msg))

    fake_tray_mod = SimpleNamespace(tray_supported=lambda _os: True, TrayIcon=FakeTray)
    monkeypatch.setattr(runtime.importlib, "import_module", lambda _name: fake_tray_mod)
    icon = runtime._start_tray(session)
    assert icon is started_icons[0]
    icon.kw["on_toggle"]()
    icon.kw["on_history"]()
    icon.kw["on_incognito"](True)
    assert view.toggled and view.history_shown and ctrl.incognito == [True]

    # When history is None, open_history notifies error; unsupported tray returns None.
    session_no_hist = runtime._Session(
        session.cfg, view, backends, None, ctrl, session.stt, lambda: None
    )
    fake_tray_mod.tray_supported = lambda _os: False
    assert runtime._start_tray(session_no_hist) is None
    view.on_history()
    assert "History unavailable" in view.statuses[-1][0]
