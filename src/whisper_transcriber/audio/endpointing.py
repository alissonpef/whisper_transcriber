"""Streaming speech start and end detection (RF-02, T1.4).

Two layers:

1. :class:`EnergyGate`: block level in dBFS against a threshold that tracks the noise floor
   (exponential moving average of non-speech blocks). Cheap and runs on every block.
2. Silero VAD (ONNX bundled in faster-whisper, no torch): only queried on a 1.0 s sliding
   window when the gate indicates possible speech start or end.

``transcribe()``'s ``vad_filter`` does not work for this: it resets state on every call and
uses ``min_silence_duration_ms=2000``; it is good for trimming a segment, not for finding the
end of speech while the user is still recording.
"""

from __future__ import annotations

import importlib
import math
import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, Protocol, TypedDict, Unpack

import numpy as np
from numpy.typing import NDArray

from whisper_transcriber.logging_setup import get_logger, redacted_exception

log = get_logger("audio.endpointing")

SpeechFn = Callable[[NDArray[np.float32]], list[tuple[int, int]]]
"""Takes an audio window and returns speech spans ``(start, end)`` in samples."""

SILENCE_DBFS = -90.0  # Floor digital silence to prevent negative infinity skewing averages.


@dataclass(frozen=True, slots=True)
class EndpointEvent:
    kind: Literal["speech_start", "speech_end"]
    sample: int  # Position within the session.


class Endpointer(Protocol):
    def feed(self, block: NDArray[np.float32]) -> list[EndpointEvent]: ...  # 512 amostras
    def reset(self) -> None: ...


def block_dbfs(block: NDArray[np.float32]) -> float:
    """Block RMS in dBFS (0 dBFS = 1.0 peak sine wave ≈ -3 dB; silence → -90)."""
    if block.size == 0:
        return SILENCE_DBFS
    rms = float(np.sqrt(np.mean(np.square(block, dtype=np.float64))))
    if rms <= 0.0:
        return SILENCE_DBFS
    return max(SILENCE_DBFS, 20.0 * math.log10(rms))


class EnergyGate:
    """Energy gate with adaptive noise floor.

    ``threshold = max(gate_dbfs, noise_floor + margin_db)``. The floor is only updated with
    blocks that the caller classified as non-speech (:meth:`update_floor`); it drops fast
    and rises slowly, so sudden background noise does not look like speech for long and an
    isolated spike does not raise the threshold.
    """

    def __init__(
        self,
        gate_dbfs: float = -50.0,
        *,
        margin_db: float = 10.0,
        alpha_up: float = 0.05,
        alpha_down: float = 0.3,
    ) -> None:
        self.gate_dbfs = gate_dbfs
        self.margin_db = margin_db
        self.alpha_up = alpha_up
        self.alpha_down = alpha_down
        self.noise_floor = gate_dbfs - margin_db

    @property
    def threshold(self) -> float:
        return max(self.gate_dbfs, self.noise_floor + self.margin_db)

    def is_loud(self, dbfs: float) -> bool:
        return dbfs > self.threshold

    def update_floor(self, dbfs: float) -> None:
        dbfs = max(dbfs, SILENCE_DBFS)
        alpha = self.alpha_up if dbfs > self.noise_floor else self.alpha_down
        self.noise_floor += alpha * (dbfs - self.noise_floor)

    def reset(self) -> None:
        self.noise_floor = self.gate_dbfs - self.margin_db


def silero_speech_fn(
    *,
    threshold: float = 0.5,
    sample_rate: int = 16_000,
    min_silence_ms: int = 100,
) -> SpeechFn:
    """Silero VAD from faster-whisper (``silero_vad_v6.onnx`` + onnxruntime), lazy import.

    ``get_speech_timestamps(audio, vad_options=None, sampling_rate=16000, **kwargs)`` was
    verified in faster-whisper 1.2.1 (D-010): returns ``[{"start": n, "end": m}, ...]``.
    """
    importlib.import_module("faster_whisper.vad")
    _vad_module = sys.modules["faster_whisper.vad"]
    VadOptions = _vad_module.VadOptions
    get_speech_timestamps = _vad_module.get_speech_timestamps

    options = VadOptions(
        threshold=threshold,
        min_speech_duration_ms=0,
        min_silence_duration_ms=min_silence_ms,
        speech_pad_ms=0,
    )

    def speech(window: NDArray[np.float32]) -> list[tuple[int, int]]:
        found = get_speech_timestamps(window, vad_options=options, sampling_rate=sample_rate)
        return [(int(s["start"]), int(s["end"])) for s in found]

    return speech


@dataclass(frozen=True, slots=True)
class EndpointerSettings:
    sample_rate: int = 16_000
    endpoint_silence_ms: int = 700
    min_speech_ms: int = 250
    vad_threshold: float = 0.5
    energy_gate_dbfs: float = -50.0
    window_s: float = 1.0
    check_interval_ms: int = 96


class SileroEndpointer:
    """:class:`Endpointer` with energy gate + VAD on a 1.0 s window.

    - **Start:** when there are ≥ ``min_speech_ms`` of blocks above the gate, VAD confirms on
      the window; the ``speech_start`` event points to the start of the detected speech.
    - **End:** when the gate stays below the threshold for ``endpoint_silence_ms``, VAD checks
      the window; if the last speech ended ≥ ``endpoint_silence_ms`` ago, emits ``speech_end``
      at the position where it ended. Quiet speech (below the gate, yet recognized by VAD)
      postpones the end.

    With ``speech_fn=None`` it uses energy only (no model): this is the test mode and the
    fallback if Silero fails to load.
    """

    def __init__(
        self,
        *,
        settings: EndpointerSettings | None = None,
        speech_fn: SpeechFn | Literal["silero"] | None = "silero",
    ) -> None:
        settings = settings or EndpointerSettings()
        self.sample_rate = settings.sample_rate
        self.endpoint_samples = int(settings.sample_rate * settings.endpoint_silence_ms / 1000)
        self.min_speech_samples = int(settings.sample_rate * settings.min_speech_ms / 1000)
        self.window_samples = int(settings.sample_rate * settings.window_s)
        self.check_interval = int(settings.sample_rate * settings.check_interval_ms / 1000)
        self._reset_loud_after = int(settings.sample_rate * 0.3)
        self.gate = EnergyGate(settings.energy_gate_dbfs)
        self._vad_threshold = settings.vad_threshold
        self._speech_fn: SpeechFn | None
        if speech_fn == "silero":
            self._speech_fn = self._load_silero()
        else:
            self._speech_fn = speech_fn
        self.reset()

    def reset(self) -> None:
        self.gate.reset()
        self._window = np.zeros(0, dtype=np.float32)
        self._levels: list[float] = []  # Block levels support the energy-only fallback.
        self._block_sizes: list[int] = []
        self._total = 0
        self._in_speech = False
        self._loud_samples = 0
        self._quiet_run = 0
        self._last_check = -(10**9)

    @property
    def in_speech(self) -> bool:
        return self._in_speech

    @property
    def uses_vad(self) -> bool:
        return self._speech_fn is not None

    def feed(self, block: NDArray[np.float32]) -> list[EndpointEvent]:
        block = np.asarray(block, dtype=np.float32).reshape(-1)
        n = block.size
        if n == 0:
            return []
        level = block_dbfs(block)
        self._push(block, level)
        loud = self.gate.is_loud(level)
        if not self._in_speech:
            event = self._detect_start(loud, n, level)
        else:
            event = self._detect_end(loud, n)
        return [event] if event is not None else []

    def _detect_start(self, loud: bool, size: int, level: float) -> EndpointEvent | None:
        if loud:
            self._loud_samples += size
            self._quiet_run = 0
        else:
            self.gate.update_floor(level)
            self._quiet_run += size
            if self._quiet_run >= self._reset_loud_after:
                self._loud_samples = 0
        if self._loud_samples < self.min_speech_samples or not self._due():
            return None
        start = self._confirm_start()
        if start is None:
            self.gate.update_floor(level)
            return None
        self._in_speech = True
        self._quiet_run = 0
        return EndpointEvent("speech_start", start)

    def _detect_end(self, loud: bool, size: int) -> EndpointEvent | None:
        self._quiet_run = 0 if loud else self._quiet_run + size
        if self._quiet_run < self.endpoint_samples or not self._due():
            return None
        end = self._confirm_end()
        if end is None:
            return None
        self._in_speech = False
        self._loud_samples = 0
        return EndpointEvent("speech_end", end)

    def _push(self, block: NDArray[np.float32], level: float) -> None:
        self._total += block.size
        self._window = np.concatenate((self._window, block))[-self.window_samples :]
        self._levels.append(level)
        self._block_sizes.append(block.size)
        while sum(self._block_sizes) > self.window_samples and len(self._block_sizes) > 1:
            self._levels.pop(0)
            self._block_sizes.pop(0)

    def _due(self) -> bool:
        if self._total - self._last_check < self.check_interval:
            return False
        self._last_check = self._total
        return True

    @property
    def _window_start(self) -> int:
        return self._total - self._window.size

    def _speech_in_window(self) -> list[tuple[int, int]]:
        if self._speech_fn is not None:
            try:
                return self._speech_fn(self._window)
            except (
                Exception
            ) as exc:  # Keep native voice activity detection failures inside this boundary.
                log.warning(
                    "Native voice activity detection failed (%s)",
                    type(exc).__name__,
                    exc_info=redacted_exception(exc),
                )
                self._speech_fn = None
        return self._energy_speech()

    def _energy_speech(self) -> list[tuple[int, int]]:
        """Spans above the gate in the window, merging gaps < 100 ms."""
        spans: list[tuple[int, int]] = []
        pos = self._window.size - sum(self._block_sizes)
        max_gap = int(self.sample_rate * 0.1)
        threshold = self.gate.threshold
        for level, size in zip(self._levels, self._block_sizes, strict=True):
            if level > threshold:
                if spans and pos - spans[-1][1] <= max_gap:
                    spans[-1] = (spans[-1][0], pos + size)
                else:
                    spans.append((max(pos, 0), pos + size))
            pos += size
        return spans

    def _confirm_start(self) -> int | None:
        spans = self._speech_in_window()
        voiced = sum(end - start for start, end in spans)
        if not spans or voiced < min(self.min_speech_samples, self._window.size // 2):
            return None
        return self._window_start + spans[0][0]

    def _confirm_end(self) -> int | None:
        spans = self._speech_in_window()
        # With no speech in the window, the gate marks the end of speech.
        last_end = self._window_start + spans[-1][1] if spans else self._total - self._quiet_run
        if self._total - last_end < self.endpoint_samples:
            return None  # Recent quiet speech delays the endpoint.
        return last_end

    def _load_silero(self) -> SpeechFn | None:
        try:
            fn = silero_speech_fn(threshold=self._vad_threshold, sample_rate=self.sample_rate)
            fn(
                np.zeros(self.window_samples, dtype=np.float32)
            )  # Warm up ONNX before recording starts.
        except Exception as exc:  # Keep Silero warmup failures inside this boundary.
            log.warning(
                "Silero warmup failed (%s)", type(exc).__name__, exc_info=redacted_exception(exc)
            )
            return None
        else:
            return fn


class _EndpointerSettings(TypedDict, total=False):
    sample_rate: int
    endpoint_silence_ms: int
    min_speech_ms: int
    window_s: float
    check_interval_ms: int
    energy_gate_dbfs: float
    vad_threshold: float


def energy_endpointer(**kwargs: Unpack[_EndpointerSettings]) -> SileroEndpointer:
    """Energy-only endpointer (deterministic; used in tests and as fallback)."""
    return SileroEndpointer(settings=EndpointerSettings(**kwargs), speech_fn=None)
