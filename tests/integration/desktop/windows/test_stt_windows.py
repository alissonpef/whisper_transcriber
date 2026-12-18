"""[W] RF-39: CUDA DLL directories before importing CTranslate2."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from tests.fakes import whisper_factory
from whisper_transcriber.config import SttSection
from whisper_transcriber.stt.faster_whisper_stt import FasterWhisperSTT

pytestmark = pytest.mark.windows


def test_windows_dll_dirs_added(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dll_dir = tmp_path / "nvidia" / "cublas" / "bin"
    dll_dir.mkdir(parents=True)
    added: list[str] = []
    real = os.add_dll_directory

    def spy(path: str) -> Any:
        added.append(path)
        return real(path)  # chamada real do Windows: a pasta precisa existir

    monkeypatch.setattr(os, "add_dll_directory", spy)
    env = {"PATH": os.environ.get("PATH", "")}
    stt = FasterWhisperSTT(
        SttSection(device="cpu", cuda_dll_dirs=[str(dll_dir)]),
        os_name="windows",
        environ=env,
        model_factory=whisper_factory(),
    )
    stt.load()
    assert added == [os.path.normpath(dll_dir)]
    assert env["PATH"].split(os.pathsep)[0] == os.path.normpath(dll_dir)


def test_dll_dirs_ignored_outside_windows_config(tmp_path: Path) -> None:
    env: dict[str, str] = {}
    stt = FasterWhisperSTT(
        SttSection(device="cpu", cuda_dll_dirs=[str(tmp_path)]),
        os_name="linux",
        environ=env,
        model_factory=whisper_factory(),
    )
    stt.load()
    assert "PATH" not in env
