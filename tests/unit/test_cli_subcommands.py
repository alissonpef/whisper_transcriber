"""CLI subcommand tests for ``glossary``, ``history``, and ``tts``."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from tests.fakes import FakeClipboard
from whisper_transcriber import cli
from whisper_transcriber.config import load_config
from whisper_transcriber.desktop import doctor
from whisper_transcriber.history.store import HistoryEntry, open_store
from whisper_transcriber.tts.piper_tts import voice_files


def _run_json(capsys: pytest.CaptureFixture[str], *argv: str) -> Any:
    assert cli.main(list(argv)) == cli.EXIT_OK
    return json.loads(capsys.readouterr().out)


def test_glossary_check_reports_budget(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def words(text: str) -> int:
        return len(text.replace(",", " , ").split())  # 1 token per word and per comma.

    monkeypatch.setattr(cli, "_glossary_counter", lambda _model, _revision: (words, True))
    cfg = load_config()
    path = cfg.glossary_file
    path.parent.mkdir(parents=True, exist_ok=True)
    terms = [f"term{i}" for i in range(80)]  # 80 words + 79 commas > 120 tokens.
    path.write_text("pytest => pi test | pytaste\n" + "\n".join(terms), encoding="utf-8")

    report = _run_json(capsys, "glossary", "check", "--json")
    assert report["budget"] == 120
    assert report["tokens"] <= 120
    assert report["terms"] == 81
    assert report["aliases"] == 2
    assert report.get("token_count") == "exact"
    assert report["included"][0] == "pytest"
    assert len(report["included"]) + len(report["excluded"]) == 81
    assert report["excluded"]  # Overflow terms are excluded and warned.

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
    # No database yet: returns an empty list without creating a file.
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

    # Non-interactive purge without --yes must be refused.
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
    assert cli.main(["history", "copy", str(pod), "--answer"]) == cli.EXIT_USAGE  # No answer.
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
    assert cli.main(["tts", "download"]) == cli.EXIT_OK  # Defaults to configured voice.
    assert commands[0][1:4] == ["-m", "piper_tts.download_voices", "pt_BR-faber-medium"]
    assert commands[0][-2:] == ["--data-dir", str(cfg.voices_dir)]
    assert "installed" in capsys.readouterr().out

    assert cli.main(["tts", "download"]) == cli.EXIT_OK  # Already installed; no re-download.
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
    assert len(calls) == 1  # Offline mode must not invoke the downloader.


def test_tts_download_timeout_exits_unavailable(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def timed_out(command: list[str], *, timeout_s: int) -> int:
        raise subprocess.TimeoutExpired(command, timeout_s)

    monkeypatch.setattr(doctor, "module_installed", lambda name: name == "piper_tts")
    monkeypatch.setattr(cli, "_run_downloader", timed_out)
    assert cli.main(["tts", "download"]) == cli.EXIT_UNAVAILABLE
    assert "voice download timed out" in capsys.readouterr().err
