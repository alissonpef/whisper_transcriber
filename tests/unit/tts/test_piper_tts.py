"""Piper adapter with mocked module (CI runs without the ``tts`` extra)."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from whisper_transcriber.config import TtsSection
from whisper_transcriber.tts.piper_tts import (
    PiperTTS,
    TtsUnavailable,
    download_command,
    voice_files,
    voice_installed,
)


class FakeVoice:
    def __init__(self, sample_rate: int = 22_050) -> None:
        self.config = SimpleNamespace(sample_rate=sample_rate)
        self.calls: list[tuple[str, Any]] = []

    def synthesize(self, text: str, syn_config: Any = None) -> Any:
        self.calls.append((text, syn_config))
        for n in (300, 0, 200):
            yield SimpleNamespace(audio_int16_array=np.ones(n, np.int16), sample_rate=22_050)


class FakePiper:
    def __init__(self, *, cuda_fails: bool = False) -> None:
        self.loads: list[dict[str, Any]] = []
        self.cuda_fails = cuda_fails
        self.voice = FakeVoice()
        outer = self

        class PiperVoice:
            @staticmethod
            def load(model: Path, config_path: Path, use_cuda: bool) -> FakeVoice:
                outer.loads.append({"model": model, "config": config_path, "cuda": use_cuda})
                if use_cuda and outer.cuda_fails:
                    raise RuntimeError("CUDAExecutionProvider not available")
                return outer.voice

        self.PiperVoice = PiperVoice
        self.SynthesisConfig = SimpleNamespace


def install_voice(voices_dir: Path, voice: str = "pt_BR-faber-medium") -> None:
    voices_dir.mkdir(parents=True, exist_ok=True)
    for path in voice_files(voices_dir, voice):
        path.write_bytes(b"x")


def test_missing_voice_points_to_download(tmp_path: Path) -> None:
    tts = PiperTTS(TtsSection(), tmp_path, piper_loader=FakePiper)
    assert not tts.available()
    with pytest.raises(TtsUnavailable, match="wt tts download pt_BR-faber-medium"):
        tts.load()


def test_load_and_synthesize(tmp_path: Path) -> None:
    install_voice(tmp_path)
    piper = FakePiper()
    tts = PiperTTS(TtsSection(length_scale=1.1), tmp_path, piper_loader=lambda: piper)
    assert tts.available() and not tts.loaded

    chunks = list(tts.synthesize("Hello, world."))  # carrega sob demanda
    assert tts.loaded and tts.sample_rate == 22_050
    assert [len(c.pcm) for c in chunks] == [300, 200]  # chunk vazio é descartado
    assert all(c.pcm.dtype == np.int16 and c.sample_rate == 22_050 for c in chunks)
    assert piper.voice.calls[0][1].length_scale == 1.1
    load = piper.loads[0]
    assert load["model"].name == "pt_BR-faber-medium.onnx"
    assert load["config"].name == "pt_BR-faber-medium.onnx.json"
    assert load["cuda"] is False
    assert list(tts.synthesize("   ")) == []
    tts.load()  # idempotente
    assert len(piper.loads) == 1


def test_cuda_failure_falls_back_to_cpu(tmp_path: Path) -> None:
    install_voice(tmp_path)
    piper = FakePiper(cuda_fails=True)
    tts = PiperTTS(TtsSection(use_cuda=True), tmp_path, piper_loader=lambda: piper)
    tts.load()
    assert [load["cuda"] for load in piper.loads] == [True, False]
    assert not tts.used_cuda


def test_piper_not_installed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "piper_tts", None)
    install_voice(tmp_path)
    with pytest.raises(TtsUnavailable, match="extra tts"):
        PiperTTS(TtsSection(), tmp_path).load()


def test_download_command_uses_piper_downloader(tmp_path: Path) -> None:
    command = download_command("pt_BR-faber-medium", tmp_path)
    assert command[1:4] == ["-m", "piper_tts.download_voices", "pt_BR-faber-medium"]
    assert command[-2:] == ["--data-dir", str(tmp_path)]
    assert not voice_installed(tmp_path, "pt_BR-faber-medium")
