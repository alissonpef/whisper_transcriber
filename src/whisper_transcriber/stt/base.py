"""STT contracts (Section 5.6)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np
from numpy.typing import NDArray

Device = Literal["cuda", "cpu", "mps"]  # "mps" is experimental opt-in on macOS (RF-38, P2).
SegmentReason = Literal["endpoint", "max_len", "stop"]


@dataclass(frozen=True, slots=True)
class RuntimeInfo:
    model: str
    device: Device
    compute_type: str
    fell_back: bool = False


@dataclass(frozen=True, slots=True)
class Segment:
    """Contiguous audio chunk; concatenating all Segments in a session == captured audio."""

    session_id: str
    index: int
    audio: NDArray[np.float32]
    start_sample: int
    is_final: bool
    reason: SegmentReason


@dataclass(frozen=True, slots=True)
class Transcript:
    text: str
    raw_text: str
    audio_secs: float
    elapsed_ms: int
    no_speech: bool
    avg_logprob: float | None = None


@dataclass(frozen=True, slots=True)
class SttRequest:
    hotwords: str | None = None
    initial_prompt: str | None = None
    language: str = "pt"


class SpeechToText(Protocol):
    def load(self) -> RuntimeInfo: ...

    @property
    def runtime(self) -> RuntimeInfo: ...

    def transcribe(self, audio: NDArray[np.float32], req: SttRequest) -> Transcript: ...

    def count_tokens(self, text: str) -> int: ...
