"""Small real models (``@slow``): sanity check of the real path, not quality."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from tests.conftest import REAL_VOICES_DIR
from tests.fakes import FakeSoundDevice
from whisper_transcriber.audio.capture import SoundDeviceCapture
from whisper_transcriber.bench.audio import (
    load_manifest,
    read_wav,
    resample,
)
from whisper_transcriber.bench.normalize import term_accuracy
from whisper_transcriber.config import EXAMPLE_GLOSSARY, Config, TtsSection
from whisper_transcriber.llm.local_llama import LocalLlama
from whisper_transcriber.llm.prompts import ask_messages
from whisper_transcriber.pipelines.dictation import DictationPipeline
from whisper_transcriber.stt.base import SttRequest
from whisper_transcriber.stt.faster_whisper_stt import FasterWhisperSTT, model_token_counter
from whisper_transcriber.stt.glossary import load_glossary
from whisper_transcriber.tts.piper_tts import PiperTTS, download_command, voice_installed

pytestmark = [pytest.mark.integration, pytest.mark.slow, pytest.mark.needs_network]

SR = 16_000


def _tiny_cfg(offline: bool = False, *, language: str = "pt") -> Config:
    cfg = Config()
    cfg.app.language = language
    cfg.stt.model = "tiny"
    cfg.stt.device = "cpu"
    cfg.stt.compute_type = "int8"
    cfg.privacy.offline = offline
    return cfg


def _dictate(pipeline: DictationPipeline, audio: NDArray[np.float32]) -> str:
    """A full dictation through the real pipeline (fake microphone, non-realtime)."""
    padded = np.concatenate([np.zeros(SR // 4, np.float32), audio, np.zeros(SR // 4, np.float32)])
    sd = FakeSoundDevice(padded, autoplay=True, realtime=False, pending_on_stop=2)
    pipeline.capture = SoundDeviceCapture(sd_module=sd)
    pipeline.start()
    deadline = time.monotonic() + 30
    while not sd.exhausted.is_set():
        assert time.monotonic() < deadline, "fake microphone did not finish"
        time.sleep(0.01)
    return pipeline.stop(timeout_s=60).text


def _pipeline(cfg: Config, stt: FasterWhisperSTT) -> DictationPipeline:
    pipeline = DictationPipeline(
        cfg,
        stt=stt,
        capture=SoundDeviceCapture(sd_module=FakeSoundDevice(np.zeros(1, np.float32))),
        glossary=load_glossary(EXAMPLE_GLOSSARY),
    )
    pipeline.prepare()
    return pipeline


def test_real_whisper_tiny_on_ci_tiny() -> None:
    cfg = _tiny_cfg(language="en")
    stt = FasterWhisperSTT(cfg.stt, os_name=cfg.os_name)
    pipeline = _pipeline(cfg, stt)
    assert stt.runtime.device == "cpu"

    pairs: list[tuple[tuple[str, ...], str]] = []
    silent: dict[str, str] = {}
    for clip in load_manifest("ci_tiny"):
        text = _dictate(pipeline, read_wav(clip.path))
        if clip.terms:
            pairs.append((clip.terms, text))
        else:
            silent[clip.id] = text

    accuracy = term_accuracy(pairs)
    assert accuracy >= 0.6, (accuracy, pairs)
    # Silence and noise must not produce hallucinated text (RF-08).
    assert silent == {"silence_quiet": "", "silence_noise": ""}


def test_real_whisper_tiny_offline_opens_no_sockets(monkeypatch: pytest.MonkeyPatch) -> None:
    # Ensure the model is cached (may download) before enabling network blocking.
    FasterWhisperSTT(_tiny_cfg().stt, warmup=False).load()

    attempts: list[Any] = []

    def guarded(original: Callable[..., Any]) -> Callable[..., Any]:
        def connect(self: socket.socket, address: Any) -> Any:
            if self.family in (socket.AF_INET, socket.AF_INET6):
                attempts.append(address)
                raise OSError("network blocked")
            return original(self, address)

        return connect

    monkeypatch.setattr(socket.socket, "connect", guarded(socket.socket.connect))
    monkeypatch.setattr(socket.socket, "connect_ex", guarded(socket.socket.connect_ex))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    cfg = _tiny_cfg(offline=True, language="en")
    stt = FasterWhisperSTT(cfg.stt, offline=True)
    pipeline = _pipeline(cfg, stt)
    clip = next(c for c in load_manifest("ci_tiny") if c.id == "ci003")
    text = _dictate(pipeline, read_wav(clip.path))
    assert text
    assert attempts == []


def test_cached_tokenizer_matches_loaded_model() -> None:
    """``wt glossary check`` counts tokens like the app, without loading CTranslate2."""

    stt = FasterWhisperSTT(_tiny_cfg().stt, warmup=False)
    stt.load()
    counter = model_token_counter("tiny")
    assert counter is not None
    for text in ("pytest, Kubernetes, PostgreSQL", "llama.cpp, GitHub Actions, uv", "ação"):
        assert counter(text) == stt.count_tokens(text)


def test_piper_faber_synthesizes_ptbr() -> None:
    """Real ``pt_BR-faber-medium`` voice: intelligible PT-BR audio (round-trip via Whisper)."""

    voice = "pt_BR-faber-medium"
    if not voice_installed(REAL_VOICES_DIR, voice):  # First run: download voice (CC0, ~63 MB).
        REAL_VOICES_DIR.mkdir(parents=True, exist_ok=True)
        subprocess.run(  # noqa: S603 (fixed piper-tts download command, no shell)
            download_command(voice, REAL_VOICES_DIR), check=True, timeout=600
        )

    tts = PiperTTS(TtsSection(voice=voice), REAL_VOICES_DIR)
    started = time.perf_counter()
    tts.load()
    load_s = time.perf_counter() - started
    started = time.perf_counter()
    chunks = list(tts.synthesize("Bom dia. O servidor reiniciou ontem à noite."))
    synth_s = time.perf_counter() - started

    assert tts.sample_rate == 22_050 and chunks
    pcm = np.concatenate([c.pcm for c in chunks])
    seconds = len(pcm) / tts.sample_rate
    assert 1.5 <= seconds <= 8.0, seconds
    audio = pcm.astype(np.float32) / 32768.0
    assert float(np.sqrt(np.mean(audio**2))) > 0.02  # Non-silent output.
    assert synth_s / seconds < 1.0, (load_s, synth_s, seconds)  # Faster than real time.

    cfg = _tiny_cfg()
    stt = FasterWhisperSTT(cfg.stt, os_name=cfg.os_name)
    stt.load()
    text = stt.transcribe(resample(audio, tts.sample_rate, SR), SttRequest()).text.lower()
    assert "bom dia" in text and "servidor" in text, text


@pytest.mark.gpu
def test_llama_gpu_offload() -> None:
    """Real local LLM with GPU offload: loads without falling back to CPU and responds fast.

    Fails (does not skip) if GPU-enabled ``llama_cpp`` is unavailable: this test only runs
    where hardware is required (``-m gpu``). On Windows, ``WT_CUDA_DLL_DIRS`` (separated by
    ``os.pathsep``) lists DLL directories (cuBLAS, CUDA runtime, llama); ``WT_LLAMA_PATH``
    points to a separate CUDA-enabled ``llama_cpp`` installation, if any.
    """

    extra = os.environ.get("WT_LLAMA_PATH")
    if extra:
        sys.path.insert(0, extra)
    dll_dirs = [d for d in os.environ.get("WT_CUDA_DLL_DIRS", "").split(os.pathsep) if d]
    if dll_dirs:
        os.environ["PATH"] = os.pathsep.join(dll_dirs) + os.pathsep + os.environ["PATH"]
        if hasattr(os, "add_dll_directory"):
            for folder in dll_dirs:
                os.add_dll_directory(folder)

    cfg = Config()
    llm = LocalLlama(cfg.llm.local, offline=False)
    assert llm.gpu_offload_supported(), "llama_cpp has no GPU offload support (CUDA/Metal)"
    llm.load()
    assert not llm.fell_back and llm.gpu_layers != 0, (llm.fell_back, llm.gpu_layers)

    def ask() -> tuple[float, str]:
        started = time.perf_counter()
        first: float | None = None
        pieces: list[str] = []
        for delta in llm.stream(
            ask_messages("What is a pod in Kubernetes?"),
            max_tokens=80,
            temperature=0.3,
            cancel=threading.Event(),
        ):
            if first is None:
                first = time.perf_counter() - started
            pieces.append(delta)
        assert first is not None, "LLM did not return any tokens"
        return first, "".join(pieces)

    ask()  # aquecimento (kernels CUDA)
    ttft, answer = ask()
    assert answer.strip()
    assert ttft * 1000 <= 500, f"TTFT {ttft * 1000:.0f} ms > 500 ms (RNF-10)"
