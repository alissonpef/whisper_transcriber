"""CLI ``wt`` (Section 5.10): doctor, config, logs, exit codes."""

from __future__ import annotations

import json
import subprocess
import tomllib
from pathlib import Path
from typing import Any

import pytest

from tests.fakes import FakeClipboard
from whisper_transcriber import cli
from whisper_transcriber.config import EXAMPLE_CONFIG, Config, load_config
from whisper_transcriber.desktop import doctor
from whisper_transcriber.desktop.base import PlatformInfo
from whisper_transcriber.history.store import HistoryEntry, open_store
from whisper_transcriber.paths import resolve_paths
from whisper_transcriber.tts.piper_tts import voice_files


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

    # saída humana também não quebra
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

    # 2º init sem --force: erro de uso (exit 1), não sobrescreve
    target.write_text('[stt]\nmodel = "tiny"\n', encoding="utf-8")
    assert cli.main(["config", "init"]) == cli.EXIT_USAGE
    assert "already exists" in capsys.readouterr().err
    assert "tiny" in target.read_text(encoding="utf-8")

    # show: TOML válido com a config efetiva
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

    assert cli.main(["logs"]) == cli.EXIT_UNAVAILABLE  # ainda sem log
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


def test_glossary_check_reports_budget(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def words(text: str) -> int:
        return len(text.replace(",", " , ").split())  # 1 token por palavra e por vírgula

    monkeypatch.setattr(cli, "_glossary_counter", lambda _model, _revision: (words, True))
    cfg = load_config()
    path = cfg.glossary_file
    path.parent.mkdir(parents=True, exist_ok=True)
    terms = [f"term{i}" for i in range(80)]  # 80 palavras + 79 vírgulas > 120 tokens
    path.write_text("pytest => pi test | pytaste\n" + "\n".join(terms), encoding="utf-8")

    report = _run_json(capsys, "glossary", "check", "--json")
    assert report["budget"] == 120
    assert report["tokens"] <= 120
    assert report["terms"] == 81
    assert report["aliases"] == 2
    assert report.get("token_count") == "exact"
    assert report["included"][0] == "pytest"
    assert len(report["included"]) + len(report["excluded"]) == 81
    assert report["excluded"]  # o resto ficou de fora e é avisado

    assert cli.main(["glossary", "check"]) == cli.EXIT_OK
    out = capsys.readouterr().out
    assert f"tokens: {report['tokens']}/120" in out
    assert "WARNING:" in out and "outside the 120-token budget" in out


def test_glossary_check_missing_file_and_custom_path(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(cli, "_glossary_counter", lambda _model, _revision: (lambda t: 1, False))
    assert cli.main(["glossary", "check"]) == cli.EXIT_USAGE
    assert "hotwords.example.txt" in capsys.readouterr().err

    custom = tmp_path / "mine.txt"
    custom.write_text("uv\n", encoding="utf-8")
    report = _run_json(capsys, "glossary", "check", "--path", str(custom), "--json")
    assert report["path"] == str(custom)
    assert report.get("token_count") == "approximate"


def _seed_history() -> list[int]:

    with open_store(load_config()) as store:
        ids = [
            store.add(
                HistoryEntry(
                    None,
                    "2026-12-13T09:31:00.000Z",
                    "dictation",
                    "the Kubernetes pod restarted due to out of memory",
                    stt_model="small",
                    device="cuda",
                )
            ),
            store.add(
                HistoryEntry(
                    None,
                    "2026-12-13T10:02:00.000Z",
                    "question",
                    "how do I view logs of a pod in Kubernetes",
                    answer="Use kubectl logs.",
                    backend="local",
                    stt_model="small",
                    device="cuda",
                )
            ),
            store.add(
                HistoryEntry(
                    None,
                    "2026-12-13T11:00:00.000Z",
                    "dictation",
                    "merge the branch",
                    stt_model="small",
                    device="cuda",
                )
            ),
        ]
    return [i for i in ids if i is not None]


def test_history_search_json_output(capsys: pytest.CaptureFixture[str]) -> None:
    pod, question, _merge = _seed_history()
    data = _run_json(capsys, "history", "search", "kubernetes", "--json")
    assert {row["id"] for row in data} == {pod, question}
    assert all("[Kubernetes]" in row["snippet"] for row in data)
    first = next(row for row in data if row["id"] == question)
    assert first["answer"] == "Use kubectl logs." and first["kind"] == "question"

    only_q = _run_json(capsys, "history", "search", "kubernetes", "--kind", "question", "--json")
    assert [row["id"] for row in only_q] == [question]
    assert _run_json(capsys, "history", "search", "memory", "--json")[0]["id"] == pod

    assert cli.main(["history", "search", "kubernetes"]) == cli.EXIT_OK
    out = capsys.readouterr().out
    assert f"#{pod}" in out and "[Kubernetes]" in out and out.strip().endswith("2 results")


def test_history_list_show_delete_purge(capsys: pytest.CaptureFixture[str]) -> None:
    # sem banco ainda: lista vazia e nada é criado
    assert _run_json(capsys, "history", "list", "--json") == []
    assert not load_config().history_file.exists()

    pod, question, merge = _seed_history()
    assert [r["id"] for r in _run_json(capsys, "history", "list", "--json")] == [
        merge,
        question,
        pod,
    ]
    assert _run_json(capsys, "history", "show", "last", "--json")["id"] == merge
    assert _run_json(capsys, "history", "show", str(pod), "--json")["device"] == "cuda"
    assert cli.main(["history", "show", "999"]) == cli.EXIT_USAGE

    assert cli.main(["history", "delete", str(merge)]) == cli.EXIT_OK
    assert cli.main(["history", "delete", str(merge)]) == cli.EXIT_USAGE
    capsys.readouterr()

    # purge sem --yes fora de um terminal: recusa
    assert cli.main(["history", "purge", "--all"]) == cli.EXIT_USAGE
    assert "--yes" in capsys.readouterr().err
    assert cli.main(["history", "purge", "--all", "--yes"]) == cli.EXIT_OK
    assert "2 entries deleted" in capsys.readouterr().out
    assert _run_json(capsys, "history", "list", "--json") == []  # A2.11


def test_history_copy_uses_clipboard(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:

    clipboard = FakeClipboard("before")
    monkeypatch.setattr(cli, "_history_clipboard", lambda _cfg: clipboard)
    pod, question, _merge = _seed_history()

    assert cli.main(["history", "copy", "last"]) == cli.EXIT_OK
    assert clipboard.text == "merge the branch"
    assert cli.main(["history", "copy", str(question), "--answer"]) == cli.EXIT_OK
    assert clipboard.text == "Use kubectl logs."
    assert cli.main(["history", "copy", str(pod), "--answer"]) == cli.EXIT_USAGE  # sem resposta
    assert clipboard.writes == ["merge the branch", "Use kubectl logs."]
    assert "copied" in capsys.readouterr().out


def test_history_corrupted_db_exits_unavailable(capsys: pytest.CaptureFixture[str]) -> None:
    path = load_config().history_file
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"junk" * 500)
    assert cli.main(["history", "list"]) == cli.EXIT_UNAVAILABLE
    assert "unreadable" in capsys.readouterr().err


def test_tts_download_runs_piper_downloader(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:

    cfg = load_config()
    commands: list[list[str]] = []

    def fake_downloader(command: list[str], *, timeout_s: int) -> int:
        assert timeout_s == cfg.tts.download_timeout_s
        commands.append(command)
        for path in voice_files(cfg.voices_dir, command[3]):
            path.write_bytes(b"x")
        return 0

    monkeypatch.setattr(doctor, "module_installed", lambda name: name == "piper_tts")
    monkeypatch.setattr(cli, "_run_downloader", fake_downloader)
    assert cli.main(["tts", "download"]) == cli.EXIT_OK  # padrão: a voz da config
    assert commands[0][1:4] == ["-m", "piper_tts.download_voices", "pt_BR-faber-medium"]
    assert commands[0][-2:] == ["--data-dir", str(cfg.voices_dir)]
    assert "installed" in capsys.readouterr().out

    assert cli.main(["tts", "download"]) == cli.EXIT_OK  # já existe: não baixa de novo
    assert len(commands) == 1 and "already installed" in capsys.readouterr().out
    assert cli.main(["tts", "download", "--force"]) == cli.EXIT_OK
    assert commands[1][-1] == "--force-redownload"


def test_tts_download_failures(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr(doctor, "module_installed", lambda name: name == "piper_tts")
    monkeypatch.setattr(cli, "_run_downloader", lambda c, *, timeout_s: calls.append(c) or 1)
    assert cli.main(["tts", "download", "pt_BR-nonexistent-x"]) == cli.EXIT_UNAVAILABLE
    assert "failed to download" in capsys.readouterr().err

    path = load_config().paths.config_file
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("[privacy]\noffline = true\n", encoding="utf-8")
    assert load_config().privacy.offline
    assert cli.main(["tts", "download"]) == cli.EXIT_UNAVAILABLE
    assert "offline" in capsys.readouterr().err
    assert len(calls) == 1  # offline não chega a chamar o downloader


def test_tts_download_timeout_exits_unavailable(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def timed_out(command: list[str], *, timeout_s: int) -> int:
        raise subprocess.TimeoutExpired(command, timeout_s)

    monkeypatch.setattr(doctor, "module_installed", lambda name: name == "piper_tts")
    monkeypatch.setattr(cli, "_run_downloader", timed_out)
    assert cli.main(["tts", "download"]) == cli.EXIT_UNAVAILABLE
    assert "voice download timed out" in capsys.readouterr().err
