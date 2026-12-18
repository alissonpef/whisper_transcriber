"""TTS and playback contracts (Section 5.6)."""

from __future__ import annotations

import threading
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class AudioChunk:
    pcm: NDArray[np.int16]
    sample_rate: int


class TextToSpeech(Protocol):
    sample_rate: int

    def load(self) -> None: ...

    def synthesize(self, sentence: str) -> Iterator[AudioChunk]: ...


class AudioPlayer(Protocol):
    def play(self, chunks: Iterable[AudioChunk], cancel: threading.Event) -> None: ...
