"""End-to-end dictation pipeline with fake microphone and STT (RF-02, RF-04, RNF-04)."""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from tests.fakes import FakeSoundDevice, FakeSTT, ToneWordSTT, tone_words_audio
from whisper_transcriber.audio.capture import MicrophoneUnavailable, SoundDeviceCapture
from whisper_transcriber.audio.endpointing import energy_endpointer
from whisper_transcriber.bench.audio import read_wav
from whisper_transcriber.config import Config
from whisper_transcriber.pipelines.dictation import DictationHooks, DictationPipeline
from whisper_transcriber.stt.glossary import Glossary, GlossaryWatcher, parse_hotwords

SR = 16_000
CI_TINY = Path(__file__).resolve().parents[1] / "fixtures" / "audio" / "ci_tiny"


pytestmark = pytest.mark.integration


def wait_until(predicate, timeout: float = 10.0) -> None:  # type: ignore[no-untyped-def]
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("timed out")
        time.sleep(0.005)


def silence(seconds: float) -> NDArray[np.float32]:
    return np.zeros(int(SR * seconds), dtype=np.float32)


def test_wav_to_text_with_fake_stt() -> None:
    audio = np.concatenate(
        [
            silence(0.3),
            read_wav(CI_TINY / "ci001.wav"),
            silence(1.2),
            read_wav(CI_TINY / "ci002.wav"),
            silence(0.2),
        ]
    )
    sd = FakeSoundDevice(audio, autoplay=True, realtime=False, pending_on_stop=2)
    stt = FakeSTT(["faz o merge da branch", "Roda o pai teste no container."])
    partials: list[str] = []
    cfg = Config()
    pipeline = DictationPipeline(
        cfg,
        stt=stt,
        capture=SoundDeviceCapture(sd_module=sd),
        glossary=Glossary(parse_hotwords("pytest => pai teste")),
        hooks=DictationHooks(on_partial=partials.append),
    )  # Default endpointer: real Silero ONNX over synthetic speech.
    pipeline.start()
    wait_until(sd.exhausted.is_set)
    result = pipeline.stop(timeout_s=10)

    # The 1st segment closed during recording (the fake keeps sending silence after the
    # WAV ends, so the 2nd may also close on endpoint before stop).
    assert partials[0] == "Faz o merge da branch"
    assert result.text == "Faz o merge da branch roda o pytest no container."
    assert result.segments_transcribed == 2
    assert result.samples_ok and result.samples_captured >= audio.size
    assert result.dropped_blocks == 0
    # o 2º segmento recebeu a cauda do 1º como contexto (RF-07)
    req = stt.calls[1][1]
    assert req.initial_prompt == f"{cfg.stt.style_prompt} Faz o merge da branch"
    assert req.hotwords == "pytest"
    assert not pipeline.active


def test_last_word_preserved() -> None:
    words = ["roda", "pytest", "no", "container"]
    audio = tone_words_audio(words, lead_ms=200)  # Ends right on the last word.
    sd = FakeSoundDevice(audio, autoplay=True, realtime=True, pending_on_stop=2)
    stt = ToneWordSTT()
    cfg = Config()
    pipeline = DictationPipeline(
        cfg,
        stt=stt,
        capture=SoundDeviceCapture(sd_module=sd),
        hooks=DictationHooks(endpointer_factory=energy_endpointer),
    )
    pipeline.start()
    # User releases the hotkey during the last word: tail_grace (250 ms) plus
    # 2 pending PortAudio buffer blocks still need to be captured.
    early_stop = audio.size - SR * cfg.audio.tail_grace_ms // 1000 - 2 * 512
    wait_until(lambda: sd.cursor >= early_stop)
    result = pipeline.stop(timeout_s=10)

    assert result.text.split()[-1].rstrip(".").lower() == "container"
    assert result.text.lower().split() == words
    assert result.samples_captured >= audio.size - 512
    assert result.samples_ok
    assert result.dropped_blocks == 0


def test_cancel_discards_session() -> None:
    sd = FakeSoundDevice(tone_words_audio(["roda", "pytest"]), autoplay=True)
    stt = FakeSTT(["should not appear"])
    pipeline = DictationPipeline(
        Config(),
        stt=stt,
        capture=SoundDeviceCapture(sd_module=sd),
        hooks=DictationHooks(endpointer_factory=energy_endpointer),
    )
    pipeline.start()
    wait_until(sd.exhausted.is_set)
    pipeline.cancel()
    assert not pipeline.active
    pipeline.start()  # A new session works after cancel.
    pipeline.stop(timeout_s=5)


def test_silent_session_returns_empty_text() -> None:
    sd = FakeSoundDevice(silence(1.0), autoplay=True)
    stt = FakeSTT(["Thank you for watching."])
    pipeline = DictationPipeline(
        Config(),
        stt=stt,
        capture=SoundDeviceCapture(sd_module=sd),
        hooks=DictationHooks(endpointer_factory=energy_endpointer),
    )
    pipeline.start()
    wait_until(sd.exhausted.is_set)
    result = pipeline.stop(timeout_s=5)
    assert result.text == ""
    assert stt.calls == []  # No speech: STT is never called (RF-08 a).
    assert set(result.dropped) == {"no_vad_speech"}
    assert result.dropped["no_vad_speech"] >= 1


def test_glossary_reloaded_between_sessions(tmp_path: Path) -> None:
    """RF-15: edited hotwords.txt takes effect in the next session without restarting the app."""

    path = tmp_path / "hotwords.txt"
    path.write_text("pytest => pai teste\n", encoding="utf-8")
    words = ["roda", "pytest"]
    sd = FakeSoundDevice(tone_words_audio(words, lead_ms=200, tail_ms=900), autoplay=True)
    stt = FakeSTT(["roda o pai teste", "roda o cubernetes"])
    pipeline = DictationPipeline(
        Config(),
        stt=stt,
        capture=SoundDeviceCapture(sd_module=sd),
        hooks=DictationHooks(
            glossary_watcher=GlossaryWatcher(path), endpointer_factory=energy_endpointer
        ),
    )
    pipeline.start()
    wait_until(sd.exhausted.is_set)
    first = pipeline.stop(timeout_s=5)
    assert first.text == "Roda o pytest"
    assert stt.calls[0][1].hotwords == "pytest"

    path.write_text("Kubernetes => cubernetes\n", encoding="utf-8")
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 2_000_000_000))
    sd.cursor = 0
    sd.exhausted.clear()
    pipeline.start()
    wait_until(sd.exhausted.is_set)
    second = pipeline.stop(timeout_s=5)
    assert stt.calls[-1][1].hotwords == "Kubernetes"
    assert second.text == "Roda o Kubernetes"


def test_failed_microphone_open_does_not_block_next_session() -> None:
    """Regression: if opening the microphone fails, the session must not get stuck in pipeline."""

    class FlakyCapture(SoundDeviceCapture):
        calls = 0

        def start(self, on_block):  # type: ignore[no-untyped-def]
            FlakyCapture.calls += 1
            if FlakyCapture.calls == 1:
                raise MicrophoneUnavailable("busy")
            super().start(on_block)

    sd = FakeSoundDevice(silence(1.0), autoplay=True, realtime=False, pending_on_stop=2)
    pipeline = DictationPipeline(
        Config(),
        stt=FakeSTT([""]),
        capture=FlakyCapture(sd_module=sd),
        hooks=DictationHooks(endpointer_factory=energy_endpointer),
    )
    with pytest.raises(MicrophoneUnavailable):
        pipeline.start()
    assert not pipeline.active

    pipeline.start()  # Microphone recovered: must work again.
    assert pipeline.active
    pipeline.cancel()
    assert not pipeline.active


def test_cancelled_session_never_emits_partial() -> None:
    """Regression: the partial from a cancelled session must never reappear in the popup."""

    entered, gate = threading.Event(), threading.Event()

    def slow_text(audio, req):  # type: ignore[no-untyped-def]
        entered.set()
        gate.wait(10)
        return "discarded text"

    audio = np.concatenate([silence(0.3), read_wav(CI_TINY / "ci001.wav"), silence(1.5)])
    sd = FakeSoundDevice(audio, autoplay=True, realtime=False, pending_on_stop=2)
    partials: list[str] = []
    pipeline = DictationPipeline(
        Config(),
        stt=FakeSTT(slow_text),
        capture=SoundDeviceCapture(sd_module=sd),
        hooks=DictationHooks(on_partial=partials.append),
    )
    pipeline.start()
    assert entered.wait(10), "STT did not receive any segment"
    pipeline.cancel()  # Esc while STT is still transcribing the 1st segment.
    gate.set()
    time.sleep(0.5)  # Give the stale worker time to emit a partial result.
    assert partials == []
