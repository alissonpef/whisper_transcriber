"""Lossless microphone capture (RF-04, G2, G4; rule 5.6-1).

The PortAudio callback only copies the block and calls ``on_block`` (which does ``put_nowait``
on an unbounded queue); it never blocks or drops. ``stop()`` keeps recording active for
``tail_grace_ms``, calls ``stream.stop()`` (which flushes pending buffers), and only then
clears the flag.
"""

from __future__ import annotations

import importlib
import logging
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)

BlockCallback = Callable[[NDArray[np.float32]], None]


class AudioCapture(Protocol):
    def start(self, on_block: BlockCallback) -> None: ...

    def stop(self, tail_grace_ms: int) -> int: ...

    @property
    def dropped_blocks(self) -> int: ...


class MicrophoneUnavailable(RuntimeError):
    """No input device, missing permission (macOS), or missing PortAudio (Linux)."""


def _import_sounddevice() -> Any:
    try:
        importlib.import_module("sounddevice")
        sounddevice = sys.modules["sounddevice"]
    except OSError as exc:  # PortAudio is a system dependency on Linux.
        raise MicrophoneUnavailable(
            "PortAudio not found. On Linux: sudo apt-get install libportaudio2"
        ) from exc
    return sounddevice


def _host_api_index(apis: Any, host_api: str) -> int | None:
    if host_api == "auto":
        return None
    target = host_api.lower()
    return next(
        (index for index, api in enumerate(apis) if target in str(api["name"]).lower()),
        None,
    )


def resolve_input_device(sd: Any, device: str, host_api: str) -> int | str | None:
    """Resolve the default, numeric index, or partial device name."""
    requested = device.strip().lower()
    if not requested and host_api == "auto":
        return None
    if requested.isdigit():
        return int(requested)
    apis = sd.query_hostapis()
    wanted_api = _host_api_index(apis, host_api)
    for index, info in enumerate(sd.query_devices()):
        if info["max_input_channels"] < 1:
            continue
        if wanted_api is not None and info["hostapi"] != wanted_api:
            continue
        if requested in str(info["name"]).lower():
            return index
    if requested:
        raise MicrophoneUnavailable(f"microphone {device!r} not found ({host_api})")
    if wanted_api is None:
        return None
    index = apis[wanted_api].get("default_input_device")
    return index if isinstance(index, int) else None


@dataclass(frozen=True, slots=True)
class CaptureSettings:
    """Input stream settings independent of the audio backend."""

    sample_rate: int = 16_000
    block_size: int = 512
    device: str = ""
    host_api: str = "auto"


class SoundDeviceCapture:
    """:class:`AudioCapture` using ``sounddevice.InputStream`` (16 kHz, mono, float32)."""

    def __init__(
        self,
        *,
        settings: CaptureSettings | None = None,
        on_level: Callable[[float], None] | None = None,
        sd_module: Any | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        settings = settings or CaptureSettings()
        self._sample_rate = settings.sample_rate
        self._block_size = settings.block_size
        self._device = settings.device
        self._host_api = settings.host_api
        self._on_level = on_level
        self._sd = sd_module
        self._sleep = sleep
        self._stream: Any | None = None
        self._on_block: BlockCallback | None = None
        self._recording = False
        self._lock = threading.Lock()
        self._samples = 0
        self._dropped = 0
        self._overflows = 0

    @property
    def dropped_blocks(self) -> int:
        return self._dropped

    @property
    def overflows(self) -> int:
        return self._overflows

    @property
    def samples_captured(self) -> int:
        return self._samples

    def start(self, on_block: BlockCallback) -> None:
        with self._lock:
            if self._stream is not None:
                return
            sd = self._sd or _import_sounddevice()
            self._sd = sd
            self._on_block = on_block
            self._samples = 0
            self._dropped = 0
            self._overflows = 0
            kwargs: dict[str, Any] = {
                "samplerate": self._sample_rate,
                "channels": 1,
                "dtype": "float32",
                "blocksize": self._block_size,
                "callback": self._callback,
            }
            device = resolve_input_device(sd, self._device, self._host_api)
            if device is not None:
                kwargs["device"] = device
            if self._host_api == "wasapi" and hasattr(sd, "WasapiSettings"):
                kwargs["extra_settings"] = sd.WasapiSettings(auto_convert=True)
            try:
                stream = sd.InputStream(**kwargs)
                self._recording = True
                stream.start()
            except Exception as exc:
                self._recording = False
                raise MicrophoneUnavailable(f"could not open microphone: {exc}") from exc
            self._stream = stream

    def _callback(self, indata: Any, _frames: int, _time: Any, status: Any) -> None:
        if status:
            self._overflows += 1
        if not self._recording or self._on_block is None:
            return
        block = np.array(indata[:, 0], dtype=np.float32, copy=True)
        self._samples += len(block)
        try:
            self._on_block(block)
        except Exception:  # Do not propagate exceptions into the PortAudio callback.
            self._dropped += 1
            logger.exception("on_block failed; block dropped")
        if self._on_level is not None:
            try:
                self._on_level(float(np.sqrt(np.mean(block * block))))
            except Exception:
                logger.debug("on_level failed", exc_info=True)

    def stop(self, tail_grace_ms: int) -> int:
        """Stop without losing audio; blocks until all blocks are delivered."""
        stream = self._stream
        if stream is None:
            return self._samples
        if tail_grace_ms > 0:
            self._sleep(tail_grace_ms / 1000)  # Keep recording active during the tail.
        try:
            stream.stop()  # 2) entrega os buffers pendentes
        except Exception:
            logger.exception("stream.stop() failed")
        with self._lock:
            self._recording = False  # Disable recording after pending buffers are flushed.
            self._stream = None
        try:
            stream.close()
        except Exception:
            logger.exception("stream.close() failed")
        if self._overflows:
            logger.warning("capture had %d PortAudio overflow(s)", self._overflows)
        return self._samples

    def abort(self) -> None:
        """Cancel recording, discarding pending buffers (used by cancel/Esc)."""
        stream = self._stream
        with self._lock:
            self._recording = False
            self._stream = None
        if stream is not None:
            try:
                stream.abort()
                stream.close()
            except Exception:
                logger.exception("stream abort failed")
