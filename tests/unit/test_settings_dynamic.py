"""Dynamic discovery (Gemini, GGUF, Whisper), microphones, and the settings controller."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import whisper_transcriber.settings_controller as sc_mod
from tests.fakes import FakeLLM
from whisper_transcriber.audio.devices import list_input_devices
from whisper_transcriber.catalog import CatalogSources, llm_choices, stt_models
from whisper_transcriber.config import Config
from whisper_transcriber.llm.base import BackendUnavailable, LLMError
from whisper_transcriber.llm.gemini import list_gemini_models
from whisper_transcriber.llm.quota import GeminiQuotaTracker
from whisper_transcriber.llm.selector import RewriteSelector, SelectorServices
from whisper_transcriber.paths import AppPaths
from whisper_transcriber.settings_controller import (
    SettingsController,
    cloud_status,
    restart_args,
    spawn_restart,
)
from whisper_transcriber.ui.settings_model import SettingsValues, config_updates

ENV = {"GEMINI_API_KEY": "k"}


class FakeModelsApi:
    def __init__(self, models: list[Any], boom: bool = False) -> None:
        self._models = models
        self._boom = boom

    def list(self) -> list[Any]:
        if self._boom:
            raise RuntimeError("network")
        return self._models


def fake_loader(models: list[Any], boom: bool = False) -> Any:
    class Client:
        def __init__(self, **_: Any) -> None:
            self.models = FakeModelsApi(models, boom)

    genai = SimpleNamespace(Client=Client)
    types = SimpleNamespace(HttpOptions=lambda **k: k, HttpRetryOptions=lambda **k: k)
    return lambda: (genai, types, SimpleNamespace())


def gm(name: str, actions: list[str]) -> Any:
    return SimpleNamespace(name=name, supported_actions=actions)


def test_list_gemini_models_filters_and_strips_prefix() -> None:
    models = [
        gm("models/gemini-3.5-flash-lite", ["generateContent"]),
        gm("models/gemini-4-hydrogen", ["generateContent"]),
        gm("models/gemma-4-31b-it", ["generateContent"]),
        gm("models/gemini-3.8-flash-tts", ["generateContent"]),
        gm("models/gemini-embedding-001", ["embedContent"]),
        gm("models/imagen-4", ["predict"]),
        gm("models/gemini-3.1-pro", ["generateContent", "countTokens"]),
        gm("models/gemini-4-neon", ["generateContent"]),
        gm("models/gemini-4-hydrogen", ["generateContent"]),
    ]
    found = list_gemini_models(Config(), ENV, genai_loader=fake_loader(models))
    assert found == ["gemini-3.5-flash-lite", "gemini-4-hydrogen", "gemma-4-31b-it"]


def test_list_gemini_models_needs_key_and_not_offline() -> None:
    with pytest.raises(BackendUnavailable):
        list_gemini_models(Config(), {}, genai_loader=fake_loader([]))
    cfg = Config()
    cfg.privacy.offline = True
    with pytest.raises(BackendUnavailable):
        list_gemini_models(cfg, ENV, genai_loader=fake_loader([]))


def test_list_gemini_models_wraps_network_error() -> None:
    with pytest.raises(LLMError):
        list_gemini_models(Config(), ENV, genai_loader=fake_loader([], boom=True))


def test_catalog_uses_discovered_gemini_models(tmp_path: Path) -> None:
    choices = llm_choices(
        Config(),
        CatalogSources(
            llama_installed=True,
            cloud_available=True,
            cache=tmp_path,
            gemini_models=["gemini-4-hydrogen", "gemini-3.5-flash-lite", "gemma-4-31b-it"],
        ),
    )
    gemini = [c.gemini_model for c in choices if c.kind == "gemini"]
    assert set(gemini) == {"gemini-3.5-flash-lite", "gemini-4-hydrogen", "gemma-4-31b-it"}
    assert "gemini-3.1-flash-lite" not in gemini  # API wins; static list is fallback only.
    assert Config().llm.gemini.model in gemini


def test_catalog_scans_gguf_dir_and_custom_whisper(tmp_path: Path) -> None:
    models = tmp_path / "models"
    models.mkdir()
    (models / "my-model.gguf").write_bytes(b"x")
    (models / "readme.txt").write_text("x")
    choices = llm_choices(Config(), CatalogSources(True, False, cache=tmp_path, gguf_dirs=[models]))
    mine = [c for c in choices if c.label == "my-model"]
    assert len(mine) == 1 and mine[0].model_path == str(models / "my-model.gguf")
    assert mine[0].available
    (tmp_path / "models--Systran--faster-whisper-large-v2").mkdir()
    names = {m.name: m for m in stt_models(tmp_path)}
    assert names["large-v2"].cached and "cache" in names["large-v2"].description


def test_list_input_devices_dedupes_and_ignores_outputs() -> None:
    sd = SimpleNamespace(
        query_devices=lambda: [
            {"name": "Mic A", "max_input_channels": 2},
            {"name": "Mic A", "max_input_channels": 1},  # outro host API
            {"name": "Speaker", "max_input_channels": 0},
            {"name": "Mic B", "max_input_channels": 1},
        ]
    )
    assert list_input_devices(sd) == ["Mic A", "Mic B"]


def test_list_input_devices_without_portaudio() -> None:
    def boom() -> Any:
        raise OSError("no portaudio")

    assert list_input_devices(SimpleNamespace(query_devices=boom)) == []


def test_config_updates_microphone() -> None:
    cfg = Config()
    values = SettingsValues.from_config(cfg)
    assert config_updates(cfg, values) == {}
    values.audio_device = "Mic B"
    assert config_updates(cfg, values) == {"audio": {"input_device": "Mic B"}}


def test_cloud_status_reasons() -> None:
    cfg = Config()
    assert cloud_status(cfg, {})[0] is False and "GEMINI_API_KEY" in cloud_status(cfg, {})[1]
    cfg.privacy.offline = True
    assert cloud_status(cfg, ENV) == (False, "offline mode")


def test_restart_args_drops_record() -> None:
    assert restart_args(["run", "--record", "--tray"]) == ["run", "--tray"]
    assert restart_args([]) == ["run"]


def test_spawn_restart_detaches() -> None:
    calls: list[tuple[list[str], dict[str, Any]]] = []
    spawn_restart(
        ["run"], popen=lambda cmd, **kw: calls.append((cmd, kw)), executable="py", delay_s=2
    )
    cmd, kwargs = calls[0]
    assert cmd[0] == "py" and cmd[1] == "-c" and cmd[-1] == "run" and "sleep(2)" in cmd[2]
    assert kwargs["stdin"] is subprocess.DEVNULL
    assert ("creationflags" in kwargs) == (sys.platform == "win32")


class View:
    def __init__(self) -> None:
        self.status: list[tuple[str, str]] = []
        self.labels: list[str] = []
        self.quit = False
        self.on_settings: Any = None
        self.menu: Any = None
        self.shown: dict[str, Any] = {}

    def notify_status(self, text: str, kind: str) -> None:
        self.status.append((text, kind))

    def set_rewrite_model_label(self, text: str) -> None:
        self.labels.append(text)

    def set_rewrite_models(self, source: Any, on_select: Any) -> None:
        self.menu = (source, on_select)

    def show_settings(self, **kwargs: Any) -> None:
        self.shown = kwargs

    def scheduler(self, fn: Any) -> None:
        fn()


def make_controller(
    *, save_error: bool = False
) -> tuple[SettingsController, View, list[Any], list[Any]]:
    cfg = Config()
    ctl = SimpleNamespace(llm=FakeLLM(["x"], name="local"))
    view = View()
    saved: list[Any] = []
    restarted: list[Any] = []
    selector = RewriteSelector(
        cfg,
        ctl,
        SelectorServices(
            make_local=lambda _c: FakeLLM(["x"], name="local"),
            make_cloud=lambda _c: FakeLLM(["x"], name="gemini", is_cloud=True),
            confirm_cloud=lambda: True,
            save=lambda _u: None,
            llama_installed=lambda: True,
            cloud_status=lambda: (True, ""),
            initial=ctl.llm,
            discover_gemini=lambda: ["gemini-9-x"],
        ),
    )

    def save(_cfg: Config, updates: Any) -> None:
        if save_error:
            raise OSError("disk full")
        saved.append(updates)

    sc = SettingsController(
        cfg,
        view,
        ctl,
        selector,
        quit_app=lambda: setattr(view, "quit", True),
        microphones=lambda: ["Mic A"],
        argv=["run"],
        restart=restarted.append,
        save=save,
    )
    return sc, view, saved, restarted


def test_attach_wires_menu_and_label() -> None:
    sc, view, _, _ = make_controller()
    sc.attach()
    assert view.on_settings == sc.open_settings
    choices, current = view.menu[0]()
    assert current == sc.selector.current_id and choices
    assert view.labels[-1].startswith("Qwen3.5")


def test_open_settings_passes_microphones_and_values() -> None:
    sc, view, _, _ = make_controller()
    sc.open_settings()
    assert view.shown["choices"].microphones == ["Mic A"]
    assert view.shown["values"].stt_model == Config().stt.model
    assert view.shown["on_save"] == sc.apply


def test_apply_saves_only_diffs_and_restarts() -> None:
    sc, view, saved, restarted = make_controller()
    values = SettingsValues.from_config(sc.cfg)
    values.stt_model = "medium"
    values.audio_device = "Mic A"
    assert sc.apply(values, True) is None
    assert saved == [{"stt": {"model": "medium"}, "audio": {"input_device": "Mic A"}}]
    assert restarted == [["run"]] and view.quit


def test_apply_without_changes_does_not_write() -> None:
    sc, view, saved, restarted = make_controller()
    assert sc.apply(SettingsValues.from_config(sc.cfg), False) is None
    assert saved == [] and restarted == [] and not view.quit


def test_apply_rejects_duplicate_hotkeys_and_save_errors() -> None:
    sc, _, saved, restarted = make_controller()
    values = SettingsValues.from_config(sc.cfg)
    values.hotkeys["ask"] = values.hotkeys["dictate"]
    assert "identical" in (sc.apply(values, True) or "")
    assert saved == [] and restarted == []
    sc2, _, _, restarted2 = make_controller(save_error=True)
    values = SettingsValues.from_config(sc2.cfg)
    values.stt_model = "medium"
    assert "save" in (sc2.apply(values, True) or "").lower()
    assert restarted2 == []  # Do not restart if saving failed.


def test_apply_switches_rewrite_model_live() -> None:
    sc, _view, _, _ = make_controller()
    sc.attach()
    gem = next(c for c in sc.selector.choices() if c.kind == "gemini")
    values = SettingsValues.from_config(sc.cfg, rewrite_choice=gem)
    assert sc.apply(values, False) is None
    assert sc.selector.current_id == gem.id
    assert sc.controller.llm.is_cloud


def test_cloud_status_variants(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = Config()
    cfg.llm.gemini.enabled = False
    assert cloud_status(cfg, ENV) == (False, "disabled in config.toml")

    cfg.llm.gemini.enabled = True
    monkeypatch.setattr(sc_mod, "module_installed", lambda _m: False)
    assert cloud_status(cfg, ENV) == (False, "install cloud support (cloud extra)")

    monkeypatch.setattr(sc_mod, "module_installed", lambda _m: True)
    assert cloud_status(cfg, ENV) == (True, "")


def test_make_local_cloud_initial_and_save_updates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = Config(
        paths=AppPaths(
            config_dir=tmp_path / "cfg",
            data_dir=tmp_path / "data",
            log_dir=tmp_path / "log",
            runtime_dir=tmp_path / "run",
        )
    )
    cfg.paths.ensure()

    # save_updates seeds missing config.toml before applying updates.
    written = sc_mod.save_updates(cfg, {"stt": {"model": "medium"}})
    assert written == cfg.paths.config_file
    assert 'model = "medium"' in written.read_text(encoding="utf-8")

    # make_local / make_cloud / initial_rewrite_llm fallback paths
    monkeypatch.setattr(
        sc_mod,
        "LocalLlama",
        lambda *_a, **_kw: SimpleNamespace(available=lambda: True, tag="local"),
    )
    assert sc_mod.make_local(cfg).tag == "local"  # type: ignore[union-attr]

    monkeypatch.setattr(sc_mod, "build_gemini", lambda *_a, **_kw: "cloud")
    assert sc_mod.make_cloud(cfg) == "cloud"

    cfg.rewrite.backend = "gemini"
    assert sc_mod.initial_rewrite_llm(cfg) == "cloud"

    monkeypatch.setattr(sc_mod, "make_cloud", lambda *_a, **_kw: None)
    assert sc_mod.initial_rewrite_llm(cfg).tag == "local"

    cfg.llm.local.enabled = False
    assert sc_mod.initial_rewrite_llm(cfg) is None

    cfg.rewrite.backend = "local"
    assert sc_mod.initial_rewrite_llm(cfg) is None

    monkeypatch.setattr(sc_mod, "make_cloud", lambda *_a, **_kw: "cloud")
    assert sc_mod.initial_rewrite_llm(cfg) == "cloud"


def test_settings_controller_select_quota_and_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sc, view, _saved, _restarted = make_controller()
    tracker = GeminiQuotaTracker(tmp_path / "quota.json")
    sc._quota_tracker = tracker
    view.set_quota_source = lambda fn: setattr(view, "quota_fn", fn)

    # Without active LLM, ensure_active_model selects first available choice.
    sc.controller.llm = None
    sc.attach()
    assert sc.controller.llm is not None

    # select_model updates status and label.
    gem = next(c for c in sc.selector.choices() if c.kind == "gemini")
    sc.select_model(gem.id)
    assert view.status[-1][1] == "info"
    assert sc._quota_summary(gem.gemini_model) == ""

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    assert isinstance(sc._quota_summary(gem.gemini_model), str)

    # apply with updates but restart=False notifies info.
    values = SettingsValues.from_config(sc.cfg)
    values.stt_model = "large-v3"
    assert sc.apply(values, False) is None
    assert "next launch" in view.status[-1][0]
