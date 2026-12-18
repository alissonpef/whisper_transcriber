"""Cancellable playback for TTS (RF-20, RF-21).

A single ``OutputStream`` for the entire answer (no clicks between sentences), opened on the
1st chunk. Writes happen in short blocks (``block_ms``) and ``cancel`` is checked between
them; on cancellation, ``abort()`` discards what is in PortAudio's buffer, so speech stops
in less than one block (RF-21 target: ≤ 200 ms).
"""

from __future__ import annotations

import importlib
import threading
from collections.abc import Iterable
from typing import Any

import numpy as np

from whisper_transcriber.logging_setup import get_logger
from whisper_transcriber.tts.base import AudioChunk

log = get_logger(__name__)


class PlaybackUnavailable(RuntimeError):
    """No output device or missing PortAudio."""


def _import_sounddevice() -> Any:
    try:
        sounddevice = importlib.import_module("sounddevice")
    except OSError as exc:  # PortAudio is a system dependency on Linux.
        raise PlaybackUnavailable(
            "PortAudio not found. On Linux: sudo apt-get install libportaudio2"
        ) from exc
    return sounddevice


def resolve_output_device(sd: Any, device: str) -> int | None:
    """``""`` = system default; numeric index; otherwise partial name."""
    name = device.strip()
    if not name:
        return None
    if name.isdigit():
        return int(name)
    for index, info in enumerate(sd.query_devices()):
        if info.get("max_output_channels", 0) > 0 and name.lower() in str(info["name"]).lower():
            return index
    raise PlaybackUnavailable(f"audio output {device!r} not found")


class SoundDevicePlayer:
    """:class:`~whisper_transcriber.tts.base.AudioPlayer` using ``sounddevice``."""

    def __init__(self, *, device: str = "", block_ms: int = 40, sd_module: Any | None = None):
        self._device = device
        self._block_ms = block_ms
        self._sd = sd_module

    def _open(self, sample_rate: int) -> Any:
        sd = self._sd or _import_sounddevice()
        self._sd = sd
        stream = sd.OutputStream(
            samplerate=sample_rate,
            channels=1,
            dtype="int16",
            device=resolve_output_device(sd, self._device),
            latency="low",
        )
        stream.start()
        return stream

    def play(self, chunks: Iterable[AudioChunk], cancel: threading.Event) -> None:
        stream: Any = None
        rate = 0
        try:
            for chunk in chunks:
                if cancel.is_set():
                    break
                if stream is None or chunk.sample_rate != rate:
                    if stream is not None:
                        stream.stop()
                        stream.close()
                    rate = chunk.sample_rate
                    stream = self._open(rate)
                self._write_chunk(stream, chunk, cancel)
            if stream is not None:
                if cancel.is_set():
                    stream.abort()  # Discard buffered audio for immediate cancellation.
                else:
                    stream.stop()  # deixa tocar o que falta
        finally:
            if stream is not None:
                stream.close()

    def _write_chunk(self, stream: Any, chunk: AudioChunk, cancel: threading.Event) -> None:
        block = max(1, chunk.sample_rate * self._block_ms // 1000)
        pcm = np.ascontiguousarray(chunk.pcm, dtype=np.int16).reshape(-1, 1)
        for start in range(0, len(pcm), block):
            if cancel.is_set():
                return
            if stream.write(pcm[start : start + block]):
                log.debug("playback: underflow")
