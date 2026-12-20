from __future__ import annotations

import queue
import threading
import time

import numpy as np
import pytest

from tests.fakes import FakeSoundDevice
from whisper_transcriber.audio.capture import (
    CaptureSettings,
    MicrophoneUnavailable,
    SoundDeviceCapture,
    resolve_input_device,
)


def test_capture_applies_input_settings() -> None:
    sd = FakeSoundDevice(np.zeros(256, np.float32))
    settings = CaptureSettings(sample_rate=8_000, block_size=256, device="Fake Mic")
    capture = SoundDeviceCapture(settings=settings, sd_module=sd)

    capture.start(lambda _block: None)
    stream = sd.streams[0]
    assert (stream.samplerate, stream.blocksize, stream.kwargs["device"]) == (8_000, 256, 0)
    capture.stop(tail_grace_ms=0)


def test_stop_delivers_pending_blocks() -> None:
    sd = FakeSoundDevice(np.ones(512 * 20, np.float32), pending_on_stop=3)
    out: queue.Queue[np.ndarray] = queue.Queue()
    capture = SoundDeviceCapture(sd_module=sd, sleep=lambda _s: None)
    capture.start(out.put_nowait)
    sd.streams[0].emit(4)

    total = capture.stop(tail_grace_ms=0)

    assert total == 7 * 512  # 4 during capture + 3 pending delivered by stream.stop().
    assert out.qsize() == 7  # Nothing was drained or discarded.
    assert sd.streams[0].closed


def test_stop_keeps_tail_grace_period() -> None:
    sd = FakeSoundDevice(np.ones(512 * 100, np.float32), pending_on_stop=0)
    received: list[np.ndarray] = []
    slept: list[float] = []

    def fake_sleep(seconds: float) -> None:
        # During the tail window the flag stays enabled: arriving blocks are accepted.
        slept.append(seconds)
        sd.streams[0].emit(8)

    capture = SoundDeviceCapture(sd_module=sd, sleep=fake_sleep)
    capture.start(received.append)
    total = capture.stop(tail_grace_ms=250)

    assert slept == [0.25]
    assert len(received) == 8
    assert total == 8 * 512


def test_stop_tail_grace_real_time() -> None:
    sd = FakeSoundDevice(np.ones(16_000 * 3, np.float32), autoplay=True, realtime=True)
    received: list[np.ndarray] = []
    capture = SoundDeviceCapture(sd_module=sd)
    capture.start(received.append)
    time.sleep(0.2)
    before = sum(len(b) for b in received)
    capture.stop(tail_grace_ms=250)
    after = sum(len(b) for b in received)
    assert after - before >= 0.2 * 16_000  # ~250 ms de cauda capturados (+ pendentes)


def test_queue_unbounded_no_drops() -> None:
    sd = FakeSoundDevice(np.ones(512 * 2000, np.float32), pending_on_stop=1)
    out: queue.Queue[np.ndarray] = queue.Queue()  # Unbounded: stalled consumer loses nothing.
    capture = SoundDeviceCapture(sd_module=sd, sleep=lambda _s: None)
    capture.start(out.put_nowait)
    sd.streams[0].emit(1999)
    capture.stop(tail_grace_ms=0)

    assert capture.dropped_blocks == 0
    assert out.qsize() == 2000
    assert capture.samples_captured == 2000 * 512


def test_callback_never_raises_and_counts_drop() -> None:
    sd = FakeSoundDevice(np.ones(512 * 4, np.float32))

    def broken(_block: np.ndarray) -> None:
        raise RuntimeError("broken consumer")

    capture = SoundDeviceCapture(sd_module=sd, sleep=lambda _s: None)
    capture.start(broken)
    sd.streams[0].emit(2)
    assert capture.dropped_blocks == 2


def test_callback_ignores_blocks_after_stop_and_abort_discards() -> None:
    sd = FakeSoundDevice(np.ones(512 * 10, np.float32), pending_on_stop=5)
    received: list[np.ndarray] = []
    capture = SoundDeviceCapture(sd_module=sd, sleep=lambda _s: None)
    capture.start(received.append)
    capture.abort()  # cancel: pendentes descartados
    assert received == []
    assert sd.streams[0].closed


def test_level_callback_receives_rms() -> None:
    sd = FakeSoundDevice(np.full(512 * 2, 0.5, np.float32))
    levels: list[float] = []
    capture = SoundDeviceCapture(sd_module=sd, on_level=levels.append, sleep=lambda _s: None)
    capture.start(lambda _b: None)
    sd.streams[0].emit(1)
    assert levels == [pytest.approx(0.5)]


def test_resolve_input_device_by_name_and_index() -> None:
    sd = FakeSoundDevice()
    assert resolve_input_device(sd, "", "auto") is None
    assert resolve_input_device(sd, "3", "auto") == 3
    assert resolve_input_device(sd, "fake mic", "auto") == 0
    with pytest.raises(MicrophoneUnavailable):
        resolve_input_device(sd, "headset", "auto")


def test_start_failure_raises_microphone_unavailable() -> None:
    class BrokenSd(FakeSoundDevice):
        def InputStream(self, **_kwargs: object) -> object:
            raise self.PortAudioError("Invalid number of channels")

    capture = SoundDeviceCapture(sd_module=BrokenSd())
    with pytest.raises(MicrophoneUnavailable, match="could not open microphone"):
        capture.start(lambda _b: None)


def test_start_is_idempotent_and_threadsafe() -> None:
    sd = FakeSoundDevice()
    capture = SoundDeviceCapture(sd_module=sd, sleep=lambda _s: None)
    threads = [threading.Thread(target=capture.start, args=(lambda _b: None,)) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(sd.streams) == 1
    capture.stop(0)
