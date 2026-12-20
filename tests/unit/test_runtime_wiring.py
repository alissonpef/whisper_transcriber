"""Unit tests for wiring helpers in ``whisper_transcriber.runtime``."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tests.unit.test_runtime import (
    _FakeBackends,
    _FakeController,
    _FakeView,
    _make_cfg,
)
from whisper_transcriber import runtime
from whisper_transcriber.desktop.hotkey_spec import parse_hotkey


def test_tk_sequence_formats_modifiers() -> None:
    spec = parse_hotkey("ctrl+shift+space", os_name="linux")
    assert runtime._tk_sequence(spec) == "<Control-Shift-space>"


def test_create_view_and_build_ask_and_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _make_cfg(tmp_path)
    view = _FakeView()
    backends = _FakeBackends()
    info = SimpleNamespace(os="linux", session="wayland")

    modules = {
        "whisper_transcriber.desktop.factory": SimpleNamespace(
            select_backends=lambda *_a, **_kw: backends
        ),
        "whisper_transcriber.desktop.hotkey_spec": SimpleNamespace(parse_hotkey=parse_hotkey),
        "whisper_transcriber.ui.popup_window": SimpleNamespace(PopupWindow=lambda **_kw: view),
    }
    monkeypatch.setattr(runtime.importlib, "import_module", lambda name: modules[name])
    got_view, got_backends = runtime._create_view(cfg, info)
    assert got_view is view and got_backends is backends

    # _build_ask returns None when neither local LLM nor Gemini is available.
    ask_mods = {
        "whisper_transcriber.audio.playback": SimpleNamespace(SoundDevicePlayer=lambda **_kw: "pl"),
        "whisper_transcriber.llm.gemini": SimpleNamespace(build_gemini=lambda *_a, **_kw: None),
        "whisper_transcriber.llm.router": SimpleNamespace(
            LLMRouter=lambda **kw: kw,
            RouterPolicy=lambda **kw: kw,
        ),
        "whisper_transcriber.pipelines.ask": SimpleNamespace(
            AskPipeline=lambda **kw: kw,
            AskOptions=lambda **kw: kw,
        ),
        "whisper_transcriber.tts.piper_tts": SimpleNamespace(
            PiperTTS=lambda *_a: SimpleNamespace(available=lambda: False)
        ),
    }
    monkeypatch.setattr(runtime.importlib, "import_module", lambda name: ask_mods[name])
    cloud_ctx = runtime._CloudContext("tracker", [], lambda _k, _m: None, None)
    assert runtime._build_ask(cfg, None, view, cloud_ctx) is None

    # With local LLM and unavailable voice, builds AskPipeline without TTS/player.
    built = runtime._build_ask(cfg, object(), view, cloud_ctx)
    assert built["tts"] is None and built["player"] is None
    assert built["router"]["policy"]["confirm"]() is True


def test_create_pipeline_wire_settings_setup_session_and_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_cfg(tmp_path)
    view = _FakeView()
    backends = _FakeBackends()
    view.set_rewrite_models = lambda *_a: None
    view.set_rewrite_model_label = lambda *_a: None
    view.set_quota_source = lambda *_a: None

    fake_modules = {
        "whisper_transcriber.audio.capture": SimpleNamespace(
            CaptureSettings=lambda **kw: kw,
            SoundDeviceCapture=SimpleNamespace,
        ),
        "whisper_transcriber.stt.faster_whisper_stt": SimpleNamespace(
            FasterWhisperSTT=lambda *a, **kw: SimpleNamespace(
                args=a,
                kw=kw,
                loaded=False,
                runtime=SimpleNamespace(model="small", device="cpu", compute_type="int8"),
            )
        ),
        "whisper_transcriber.pipelines.dictation": SimpleNamespace(
            DictationHooks=lambda **kw: kw,
            DictationPipeline=lambda *a, **kw: SimpleNamespace(args=a, kw=kw),
        ),
        "whisper_transcriber.stt.glossary": SimpleNamespace(
            GlossaryWatcher=lambda p: p,
        ),
        "whisper_transcriber.audio.devices": SimpleNamespace(list_input_devices=lambda: ["Mic 1"]),
        "whisper_transcriber.desktop.doctor": SimpleNamespace(module_installed=lambda _m: False),
        "whisper_transcriber.llm.gemini": SimpleNamespace(
            list_gemini_models=lambda _c: ["gemini-4-hydrogen"]
        ),
        "whisper_transcriber.llm.selector": SimpleNamespace(
            SelectorServices=lambda **kw: kw,
            RewriteSelector=lambda *a: SimpleNamespace(
                choices=lambda: [],
                current_id="none",
                refresh_gemini=lambda: [],
                select=lambda _i: (False, "none"),
            ),
        ),
    }
    monkeypatch.setattr(runtime.importlib, "import_module", lambda name: fake_modules[name])
    stt, pipeline = runtime._create_pipeline(cfg, view, backends)
    assert stt.kw["language"] == cfg.app.language
    stt.kw["on_fallback"]("cuda")
    assert backends.notifications[-1][0] == "GPU unavailable"
    assert pipeline.kw["stt"] is stt

    cloud_ctx = runtime._CloudContext("tracker", [], lambda _k, _m: None, None)
    ctrl = _FakeController()
    runtime._wire_settings(cfg, view, ctrl, lambda: None, cloud_ctx)

    # _run wires setup_session -> start_hotkeys -> start_tray -> run_view and cleans up.
    session = runtime._Session(
        cfg, view, backends, SimpleNamespace(close=lambda: None), ctrl, stt, lambda: None
    )
    monkeypatch.setattr(
        runtime, "_setup_session", lambda *_a: (session, SimpleNamespace(os="linux", session="x11"))
    )
    monkeypatch.setattr(runtime, "_start_hotkeys", lambda _s: None)
    monkeypatch.setattr(runtime, "_start_tray", lambda _s: SimpleNamespace(stop=lambda: None))
    monkeypatch.setattr(runtime, "_run_view", lambda *_a, **_kw: None)
    assert runtime._run(cfg, runtime._IpcRouter(), tray=False, record=False) == 0
    assert backends.stopped is True


def test_setup_session_wires_and_cleans_up_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_cfg(tmp_path)
    view = _FakeView()
    backends = _FakeBackends()
    closed_history: list[bool] = []
    history = SimpleNamespace(close=lambda: closed_history.append(True))

    class FakeAppController:
        def __init__(self, **_kw: Any) -> None:
            self.llm = None
            self.machine = SimpleNamespace(subscribe=lambda _fn: None)

        def trigger(self, _a: str) -> str:
            return "IDLE"

        def toggle_from_popup(self) -> None:
            pass

        def undo_rewrite(self) -> None:
            pass

        def start_rewrite(self) -> bool:
            return False

        def shutdown(self) -> None:
            pass

    app_mod = SimpleNamespace(AppController=FakeAppController, AppServices=lambda **kw: kw)
    sess_mod = SimpleNamespace(detect_platform=lambda: SimpleNamespace(os="linux", session="x11"))
    monkeypatch.setattr(runtime, "_open_history", lambda _c: history)
    monkeypatch.setattr(runtime, "_create_view", lambda *_a: (view, backends))
    monkeypatch.setattr(runtime, "_create_pipeline", lambda *_a: ("stt", "pipe"))
    monkeypatch.setattr(
        runtime,
        "_prepare_cloud",
        lambda *_a: runtime._CloudContext("tr", [], lambda _k, _m: None, None),
    )
    monkeypatch.setattr(runtime, "_build_ask", lambda *_a: None)
    monkeypatch.setattr(runtime, "_wire_settings", lambda *_a: None)
    monkeypatch.setattr(
        runtime.importlib,
        "import_module",
        lambda name: app_mod if name == "whisper_transcriber.app" else sess_mod,
    )

    router = runtime._IpcRouter()
    session, info = runtime._setup_session(cfg, router)
    assert info.os == "linux"
    assert router.trigger is not None
    session.quit_app()
    assert view.destroyed is True

    # On exception during setup, backends.hotkeys.stop() and history.close() are called.
    monkeypatch.setattr(
        runtime, "_wire_settings", lambda *_a: (_ for _ in ()).throw(RuntimeError("boom"))
    )
    with pytest.raises(RuntimeError, match="boom"):
        runtime._setup_session(cfg, runtime._IpcRouter())
    assert backends.stopped is True and closed_history == [True]
