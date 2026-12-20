"""EnergyGate and SileroEndpointer (T1.4)."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray

from whisper_transcriber.audio.endpointing import (
    EndpointEvent,
    EnergyGate,
    SileroEndpointer,
    block_dbfs,
    energy_endpointer,
)
from whisper_transcriber.bench.audio import FIXTURES_AUDIO, read_wav

SR = 16_000
CI_TINY = FIXTURES_AUDIO / "ci_tiny"


def run(endpointer: SileroEndpointer, audio: NDArray[np.float32]) -> list[EndpointEvent]:
    events: list[EndpointEvent] = []
    for start in range(0, audio.size, 512):
        events.extend(endpointer.feed(audio[start : start + 512]))
    return events


def test_block_dbfs_reference_levels() -> None:
    assert block_dbfs(np.zeros(512, np.float32)) == -90.0
    assert block_dbfs(np.ones(512, np.float32)) == pytest.approx(0.0)
    assert block_dbfs(np.full(512, 0.1, np.float32)) == pytest.approx(-20.0)
    assert block_dbfs(np.zeros(0, np.float32)) == -90.0


def test_energy_gate_floor_adapts_to_steady_noise() -> None:
    gate = EnergyGate(-50.0, margin_db=10.0)
    assert gate.threshold == -50.0
    for _ in range(200):
        gate.update_floor(-35.0)
    assert gate.noise_floor == pytest.approx(-35.0, abs=0.5)
    assert gate.threshold == pytest.approx(-25.0, abs=0.5)
    assert not gate.is_loud(-34.0) and gate.is_loud(-15.0)
    for _ in range(50):  # Noise disappears: noise floor drops quickly.
        gate.update_floor(-200.0)
    assert gate.threshold == -50.0
    gate.reset()
    assert gate.noise_floor == -60.0


def test_energy_endpointer_events_on_tones() -> None:
    audio = np.concatenate(
        [np.zeros(SR // 2, np.float32), 0.3 * np.ones(SR, np.float32), np.zeros(SR, np.float32)]
    )
    events = run(energy_endpointer(), audio)
    assert [e.kind for e in events] == ["speech_start", "speech_end"]
    assert abs(events[0].sample - SR // 2) <= 512
    assert abs(events[1].sample - 3 * SR // 2) <= 512


def test_silero_detects_real_speech_boundaries() -> None:
    speech = read_wav(CI_TINY / "ci001.wav")
    audio = np.concatenate([np.zeros(SR // 2, np.float32), speech, np.zeros(SR, np.float32)])
    endpointer = SileroEndpointer()
    assert endpointer.uses_vad
    events = run(endpointer, audio)

    kinds = [e.kind for e in events]
    assert kinds[0] == "speech_start" and kinds[-1] == "speech_end"
    voiced = np.flatnonzero(np.abs(audio) > 0.01)
    first_voiced, last_voiced = int(voiced[0]), int(voiced[-1])
    assert abs(events[0].sample - first_voiced) <= SR * 0.3
    assert abs(events[-1].sample - last_voiced) <= SR * 0.3
    assert not endpointer.in_speech


def test_silero_ignores_steady_noise() -> None:
    noise = read_wav(CI_TINY / "silence_noise.wav")
    assert block_dbfs(noise) > -50.0  # Noise passes the fixed gate...
    events = run(SileroEndpointer(), np.tile(noise, 2))
    assert events == []  # ...but VAD does not confuse it with speech.


def test_vad_failure_falls_back_to_energy() -> None:
    calls = {"n": 0}

    def broken(_window: NDArray[np.float32]) -> list[tuple[int, int]]:
        calls["n"] += 1
        raise RuntimeError("broken onnx")

    endpointer = SileroEndpointer(speech_fn=broken)
    audio = np.concatenate([0.3 * np.ones(SR, np.float32), np.zeros(SR, np.float32)])
    events = run(endpointer, audio)
    assert calls["n"] == 1
    assert not endpointer.uses_vad
    assert [e.kind for e in events] == ["speech_start", "speech_end"]


def test_soft_speech_recognized_by_vad_delays_endpoint() -> None:
    """Speech below the gate that VAD still recognizes does not close the segment."""
    state = {"speech_until": 0}
    endpointer: SileroEndpointer

    def vad(window: NDArray[np.float32]) -> list[tuple[int, int]]:
        start_abs = endpointer._total - window.size
        end = min(state["speech_until"], endpointer._total) - start_abs
        return [(0, end)] if end > 0 else []

    endpointer = SileroEndpointer(speech_fn=vad)
    loud = 0.3 * np.ones(SR, np.float32)
    soft = 0.001 * np.ones(SR, np.float32)  # -60 dBFS: abaixo do gate
    state["speech_until"] = 2 * SR  # The "VAD" reports speech up to 2 s.
    events = run(endpointer, np.concatenate([loud, soft, np.zeros(SR, np.float32)]))
    assert [e.kind for e in events] == ["speech_start", "speech_end"]
    assert events[1].sample == 2 * SR


def test_reset_clears_state() -> None:
    endpointer = energy_endpointer()
    run(endpointer, 0.3 * np.ones(SR, np.float32))
    assert endpointer.in_speech
    endpointer.reset()
    assert not endpointer.in_speech
    assert endpointer.feed(np.zeros(0, np.float32)) == []
