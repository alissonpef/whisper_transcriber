"""CLI ``wt`` (Section 5.10): doctor, config, logs, exit codes."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path
from typing import Any

import pytest

from whisper_transcriber import cli
from whisper_transcriber.config import EXAMPLE_CONFIG, Config, load_config
from whisper_transcriber.desktop import doctor
from whisper_transcriber.desktop.base import PlatformInfo
from whisper_transcriber.paths import resolve_paths


def _run_json(capsys: pytest.CaptureFixture[str], *argv: str) -> Any:
    assert cli.main(list(argv)) == cli.EXIT_OK
    return json.loads(capsys.readouterr().out)


def test_doctor_runs_without_gpu(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(doctor, "_cuda_devices_default", lambda: 0)
    report = _run_json(capsys, "doctor", "--json")

    for section in ("system", "config", "paths", "app", "backends", "stt", "llm", "audio"):
        assert section in report, section
    assert report["stt"]["device"] == "cpu"
    assert report["stt"]["compute_type"] == "int8"
    assert report["stt"]["cuda_devices"] == 0
    assert isinstance(report["llm"]["gpu_offload"], bool)
    assert isinstance(report["history"]["fts5"], bool)
    assert report["backends"]["ipc"] in ("AF_UNIX", "AF_PIPE")
    assert report["backends"]["notes"]
    assert report["app"]["running"] is False
    assert isinstance(report["problems"], list)

    # Human-readable output must not crash either.
    assert cli.main(["doctor"]) == cli.EXIT_OK
    text = capsys.readouterr().out
    assert "[stt]" in text and "[backends]" in text


def _info(os_name: str, session: str = "x11", desktop: str = "") -> PlatformInfo:
    return PlatformInfo(os=os_name, arch="x86_64", session=session, desktop=desktop)  # type: ignore[arg-type]


class FakeLlama:
    def __init__(self, offload: bool) -> None:
        self.offload = offload

    def llama_supports_gpu_offload(self) -> bool:
        return self.offload


class FakeSd:
    def query_devices(self, kind: str) -> dict[str, Any]:
        assert kind == "input"
        return {"name": "Mic USB", "hostapi": 0}

    def query_hostapis(self, index: int) -> dict[str, Any]:
        return {"name": "ALSA"}


def test_doctor_linux_sections_with_fakes(fake_runner: Any) -> None:
    cfg = load_config(os_name="linux")
    tools = {"xdotool", "xclip", "notify-send"}
    report = doctor.collect(
        cfg,
        doctor.DoctorOptions(
            info=_info("linux", "x11", "GNOME"),
            cuda_devices=lambda: 1,
            llama_module=FakeLlama(True),
            sd_module=FakeSd(),
            which=lambda name: f"/usr/bin/{name}" if name in tools else None,
            app_running=False,
            check_models=False,
        ),
    )
    assert report["linux"]["tools"]["xdotool"] is True
    assert report["linux"]["tools"]["wtype"] is False
    assert report["backends"]["paste"] == "xdotool"
    assert report["backends"]["hotkeys"] == "pynput"
    assert report["stt"] == {
        "model": "small",
        "device": "cuda",
        "compute_type": "float16",
        "cuda_devices": 1,
        "mps_devices": None,
        "cached": None,
    }
    assert report["llm"]["installed"] is True and report["llm"]["gpu_offload"] is True
    assert report["audio"] == {
        "ok": True,
        "default_input": "Mic USB",
        "host_api": "ALSA",
        "configured": "(default)",
    }
    assert "windows" not in report and "macos" not in report


def test_doctor_reports_missing_paste_backend() -> None:
    cfg = load_config(os_name="linux")
    report = doctor.collect(
        cfg,
        doctor.DoctorOptions(
            info=_info("linux", "wayland", "GNOME"),
            cuda_devices=lambda: 0,
            llama_module=FakeLlama(False),
            sd_module=FakeSd(),
            which=lambda _name: None,
            app_running=False,
            check_models=False,
        ),
    )
    assert report["backends"]["paste"] == "clipboard_only"
    assert any("only be copied to the clipboard" in p for p in report["problems"])


def test_doctor_audio_failure_is_a_problem_not_a_crash() -> None:
    class BrokenSd:
        def query_devices(self, kind: str) -> Any:
            raise OSError("PortAudio library not found")

    report = doctor.collect(
        load_config(os_name="linux"),
        doctor.DoctorOptions(
            info=_info("linux"),
            cuda_devices=lambda: 0,
            llama_module=FakeLlama(False),
            sd_module=BrokenSd(),
            which=lambda _name: None,
            app_running=False,
            check_models=False,
        ),
    )
    assert report["audio"]["ok"] is False
    assert any("PortAudio" in p for p in report["problems"])


def test_doctor_cuda_query_failure_falls_back_to_cpu() -> None:
    def boom() -> int:
        raise RuntimeError("missing driver")

    report = doctor.collect(
        load_config(os_name="linux"),
        doctor.DoctorOptions(
            info=_info("linux"),
            cuda_devices=boom,
            llama_module=FakeLlama(False),
            sd_module=FakeSd(),
            which=lambda _name: None,
            app_running=False,
            check_models=False,
        ),
    )
    assert report["stt"]["device"] == "cpu"
    assert report["stt"]["cuda_devices"] == 0


def test_doctor_macos_reports_accessibility(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(doctor, "macos_accessibility", lambda: False)
    report = doctor.collect(
        load_config(os_name="macos"),
        doctor.DoctorOptions(
            info=_info("macos", "macos"),
            cuda_devices=lambda: 0,
            llama_module=FakeLlama(True),
            sd_module=FakeSd(),
            app_running=False,
            check_models=False,
        ),
    )
    assert report["macos"]["accessibility"] is False
    assert "microphone" in report["macos"]
    assert report["stt"]["device"] == "cpu"
    assert any("Accessibility" in p for p in report["problems"])


def test_macos_accessibility_reads_is_trusted() -> None:
    class Trusted:
        IS_TRUSTED = True

    class Unknown:
        pass

    assert doctor.macos_accessibility(Trusted) is True
    assert doctor.macos_accessibility(Unknown) is None


def test_doctor_render_is_human_readable() -> None:
    report = {
        "version": "2.0.0",
        "system": {"os": "linux", "elevated": False, "desktop": ""},
        "backends": {"notes": ["paste: xdotool"], "hotkey": {"registered": True, "errors": []}},
        "problems": ["something missing"],
    }
    text = doctor.render(report)
    assert "elevated: no" in text
    assert "desktop: —" in text
    assert "    - paste: xdotool" in text
    assert "hotkey: registered=yes, errors=—" in text
    assert "! something missing" in text


def test_fts5_probe() -> None:
    assert isinstance(doctor.fts5_available(), bool)


def test_config_path_json(capsys: pytest.CaptureFixture[str]) -> None:
    data = _run_json(capsys, "config", "path", "--json")
    paths = resolve_paths()
    assert data["config"] == str(paths.config_file)
    assert data["runtime"] == str(paths.runtime_dir)
    assert set(data) >= {"config", "data", "log", "runtime", "ipc"}


def test_config_init_show_and_force(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["config", "init"]) == cli.EXIT_OK
    target = resolve_paths().config_file
    assert target.exists()
    capsys.readouterr()

    # 2nd init without --force: usage error (exit 1), does not overwrite.
    target.write_text('[stt]\nmodel = "tiny"\n', encoding="utf-8")
    assert cli.main(["config", "init"]) == cli.EXIT_USAGE
    assert "already exists" in capsys.readouterr().err
    assert "tiny" in target.read_text(encoding="utf-8")

    # show: valid TOML matching the effective config.
    assert cli.main(["config", "show"]) == cli.EXIT_OK
    out = capsys.readouterr().out
    shown = tomllib.loads(out)
    assert shown["stt"]["model"] == "tiny"
    assert shown["desktop"]["windows"]["hotkeys"] == "auto"
    data = _run_json(capsys, "config", "show", "--json")
    assert data["source"] == str(target)

    assert cli.main(["config", "init", "--force"]) == cli.EXIT_OK
    assert target.read_text(encoding="utf-8") == EXAMPLE_CONFIG.read_text(encoding="utf-8")


def test_invalid_config_exits_1(capsys: pytest.CaptureFixture[str]) -> None:
    target = resolve_paths().config_file
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text('[stt]\ndevice = "tpu"\n', encoding="utf-8")
    assert cli.main(["doctor", "--json"]) == cli.EXIT_USAGE
    assert "stt.device" in capsys.readouterr().err


def test_to_toml_roundtrip() -> None:
    data = Config().as_dict()
    data = {k: v for k, v in data.items() if k in cli.CONFIG_SECTIONS}
    assert tomllib.loads(cli.to_toml(data)) == data


def test_logs_tail_and_path(capsys: pytest.CaptureFixture[str]) -> None:
    cfg = load_config()
    log_file = cfg.log_dir / "app.log"

    assert cli.main(["logs"]) == cli.EXIT_UNAVAILABLE  # No log file yet.
    capsys.readouterr()

    log_file.parent.mkdir(parents=True, exist_ok=True)
    log_file.write_text("".join(f"line {i}\n" for i in range(5000)), encoding="utf-8")
    assert cli.main(["logs", "--tail", "3"]) == cli.EXIT_OK
    assert capsys.readouterr().out.splitlines() == ["line 4997", "line 4998", "line 4999"]

    assert cli.main(["logs", "--path"]) == cli.EXIT_OK
    assert Path(capsys.readouterr().out.strip()) == log_file


def test_tail_lines_edge_cases(tmp_path: Path) -> None:
    empty = tmp_path / "empty.log"
    empty.write_bytes(b"")
    assert cli.tail_lines(empty, 5) == []
    short = tmp_path / "short.log"
    short.write_text("a\nb\n", encoding="utf-8")
    assert cli.tail_lines(short, 10) == ["a", "b"]
    assert cli.tail_lines(short, 0) == []


def test_run_delegates_to_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, bool]] = []

    def fake_run_app(**kwargs: bool) -> int:
        calls.append(kwargs)
        return 0

    monkeypatch.setattr("whisper_transcriber.runtime.run_app", fake_run_app)
    assert cli.main(["run", "--record", "--offline"]) == 0
    assert calls == [{"tray": False, "record": True, "offline": True}]
