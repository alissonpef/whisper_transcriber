from __future__ import annotations

from pathlib import Path

import pytest

from whisper_transcriber.config import (
    EXAMPLE_CONFIG,
    ConfigError,
    init_config_file,
    load_config,
)
from whisper_transcriber.paths import AppPaths


@pytest.fixture
def app_paths(tmp_path: Path) -> AppPaths:
    return AppPaths(
        config_dir=tmp_path / "config",
        data_dir=tmp_path / "data",
        log_dir=tmp_path / "log",
        runtime_dir=tmp_path / "run",
    )


def _write(app_paths: AppPaths, body: str) -> Path:
    app_paths.config_dir.mkdir(parents=True, exist_ok=True)
    app_paths.config_file.write_text(body, encoding="utf-8")
    return app_paths.config_file


def test_defaults_load_without_file(app_paths: AppPaths) -> None:
    cfg = load_config(env={}, os_name="linux", paths=app_paths)
    assert cfg.source is None
    assert cfg.stt.model == "small"
    assert cfg.stt.device == "auto"
    assert cfg.audio.block_size == 512
    assert cfg.audio.tail_grace_ms == 250
    assert cfg.output.mode == "paste"
    assert cfg.privacy.offline is False
    assert cfg.hotkeys.dictate == "ctrl+alt+space"
    assert cfg.glossary_file == app_paths.config_dir / "hotwords.txt"
    assert cfg.history_file == app_paths.data_dir / "history.sqlite3"


def test_toml_overrides_defaults(app_paths: AppPaths) -> None:
    _write(
        app_paths,
        """
        [stt]
        model = "large-v3-turbo"
        beam_size = 3
        [audio]
        endpoint_silence_ms = 900
        [output]
        mode = "clipboard"
        [history]
        path = "{data_dir}/other.sqlite3"
        """,
    )
    cfg = load_config(env={}, os_name="linux", paths=app_paths)
    assert cfg.source == app_paths.config_file
    assert cfg.stt.model == "large-v3-turbo"
    assert cfg.stt.beam_size == 3
    assert cfg.audio.endpoint_silence_ms == 900
    assert cfg.output.mode == "clipboard"
    assert cfg.history_file == app_paths.data_dir / "other.sqlite3"
    assert cfg.stt.compute_type == "auto"  # o resto continua no default


def test_legacy_env_overrides_toml(app_paths: AppPaths) -> None:
    _write(
        app_paths,
        '[stt]\nmodel = "medium"\nrevision = "medium-pin"\n'
        'device = "cuda"\ncompute_type = "float16"\n',
    )
    env = {"WHISPER_MODEL": "small", "WHISPER_DEVICE": "CPU", "WHISPER_COMPUTE_TYPE": "int8"}
    cfg = load_config(env=env, os_name="linux", paths=app_paths)
    assert (cfg.stt.model, cfg.stt.device, cfg.stt.compute_type) == ("small", "cpu", "int8")
    assert cfg.stt.revision == ""


def test_legacy_env_invalid_value_is_ignored(app_paths: AppPaths) -> None:
    cfg = load_config(env={"WHISPER_DEVICE": "tpu"}, os_name="linux", paths=app_paths)
    assert cfg.stt.device == "auto"


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ('[stt]\nmodel = "large-v4"\n', "stt.model: 'large-v4' not supported"),
        ('[output]\nmode = "type"\n', "output.mode: 'type' not supported"),
        ('[privacy]\ncloud_clipboard = "sometimes"\n', "privacy.cloud_clipboard"),
        ("[stt]\nglossary_token_budget = 300\n", "stt.glossary_token_budget"),
        ("[audio]\ntail_grace_ms = 5000\n", "audio.tail_grace_ms"),
        ("[audio]\nendpoint_silence_ms = 100\n", "audio.endpoint_silence_ms"),
        ('[stt]\ndevice = "mps"\n', "stt.device: 'mps' is only available on macOS"),
        ('[hotkeys]\nask = "ctrl+shift+spce"\n', "hotkeys.ask: unknown key 'spce'"),
        ('[hotkeys]\nask = "ctrl+alt+space"\n', "hotkeys.ask: duplicate hotkey"),
        ('[hotkeys]\ndictate = "cmd+space"\n', "hotkeys.dictate: 'cmd' is only supported on macOS"),
        ('[stt]\nbeam_size = "5"\n', "stt.beam_size: expected integer"),
        ("[stt]\nmodelo = 1\n", "stt.modelo: unknown key"),
        ("[stt\n", "invalid TOML"),
    ],
)
def test_invalid_enum_raises_with_key_path(app_paths: AppPaths, body: str, message: str) -> None:
    _write(app_paths, body)
    with pytest.raises(ConfigError, match=message.replace("(", r"\(")):
        load_config(env={}, os_name="linux", paths=app_paths)


def test_mps_and_cmd_accepted_on_macos(app_paths: AppPaths) -> None:
    _write(app_paths, '[stt]\ndevice = "mps"\n[hotkeys]\ndictate = "cmd+shift+space"\n')
    cfg = load_config(env={}, os_name="macos", paths=app_paths)
    assert cfg.stt.device == "mps"
    assert cfg.effective_paste_combo == "cmd+v"


def test_example_config_is_valid_on_every_os(app_paths: AppPaths) -> None:
    for os_name in ("linux", "windows", "macos"):
        cfg = load_config(EXAMPLE_CONFIG, env={}, os_name=os_name, paths=app_paths)  # type: ignore[arg-type]
        assert cfg.source == EXAMPLE_CONFIG


def test_init_config_file_copies_example(app_paths: AppPaths) -> None:
    target = init_config_file(app_paths)
    assert target.read_text(encoding="utf-8") == EXAMPLE_CONFIG.read_text(encoding="utf-8")
    with pytest.raises(ConfigError, match="already exists"):
        init_config_file(app_paths)


def test_missing_explicit_path_raises(app_paths: AppPaths, tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="file not found"):
        load_config(tmp_path / "does-not-exist.toml", env={}, os_name="linux", paths=app_paths)
