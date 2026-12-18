"""Split session audio into :class:`Segment`s without losing samples (RF-02, RF-03, RF-04).

Rules:

- **Endpoint** (RF-02): on the endpointer's ``speech_end``, cut ``endpoint_cut_ms`` after the
  end of speech (inside the silence) and send the chunk to STT without waiting for stop.
- **Continuous speech** (RF-03): upon reaching ``max_segment_s``, cut at the lowest-energy
  point within the last 2 s.
- **Stop** (RF-04, rule 5.6-1): :meth:`Segmenter.finish` emits the remainder as
  ``Segment(is_final=True, reason="stop")``, bypassing VAD.
- **Invariant** (rule 5.6-2): ``samples_in == samples_out``; each sample goes into
  exactly one segment, in order.

``on_segment`` also receives ``has_speech``: ``False`` when the endpointer saw no speech in
the chunk (RF-08 a). STT can skip those chunks without breaking the invariant.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from whisper_transcriber.audio.endpointing import Endpointer, block_dbfs
from whisper_transcriber.stt.base import Segment, SegmentReason

OnSegment = Callable[[Segment, bool], None]


@dataclass(frozen=True, slots=True)
class SegmenterSettings:
    sample_rate: int = 16_000
    max_segment_s: float = 25.0
    endpoint_cut_ms: int = 300
    min_energy_window_s: float = 2.0
    energy_gate_dbfs: float = -50.0


class Segmenter:
    def __init__(
        self,
        session_id: str,
        *,
        endpointer: Endpointer,
        on_segment: OnSegment,
        settings: SegmenterSettings | None = None,
    ) -> None:
        self.session_id = session_id
        self.endpointer = endpointer
        self.on_segment = on_segment
        settings = settings or SegmenterSettings()
        self.sample_rate = settings.sample_rate
        self.max_samples = max(1, int(settings.sample_rate * settings.max_segment_s))
        self.cut_pad = int(settings.sample_rate * settings.endpoint_cut_ms / 1000)
        self.min_energy_window = int(settings.sample_rate * settings.min_energy_window_s)
        self.energy_gate_dbfs = settings.energy_gate_dbfs
        self._chunks: list[NDArray[np.float32]] = []
        self._buffered = 0
        self._seg_start = 0
        self._index = 0
        self._in_speech = False
        self._speech_in_segment = False
        self._finished = False
        self.samples_in = 0
        self.samples_out = 0

    @property
    def total(self) -> int:
        return self._seg_start + self._buffered

    @property
    def finished(self) -> bool:
        return self._finished

    def feed(self, block: NDArray[np.float32]) -> None:
        if self._finished:
            raise RuntimeError("segmenter already finished")
        block = np.asarray(block, dtype=np.float32).reshape(-1)
        if block.size == 0:
            return
        self._chunks.append(block)
        self._buffered += block.size
        self.samples_in += block.size

        for event in self.endpointer.feed(block):
            if event.kind == "speech_start":
                self._in_speech = True
                self._speech_in_segment = True
            else:  # speech_end
                self._in_speech = False
                cut = min(event.sample + self.cut_pad, self.total)
                if cut > self._seg_start and self._speech_in_segment:
                    self._emit(cut, "endpoint", has_speech=True)

        if self._buffered >= self.max_samples:
            self._emit(
                self._min_energy_cut(),
                "max_len",
                has_speech=self._speech_in_segment or self._in_speech,
            )

    def finish(self) -> Segment:
        """``END`` sentinel: emit all remaining audio as the final segment (even if empty)."""
        if self._finished:
            raise RuntimeError("segmenter already finished")
        audio = self._take(self._buffered)
        has_speech = self._speech_in_segment or self._in_speech or self._louder_than_gate(audio)
        segment = self._make(audio, "stop", final=True)
        self._finished = True
        self.on_segment(segment, has_speech)
        return segment

    def _emit(self, cut: int, reason: SegmentReason, *, has_speech: bool) -> None:
        audio = self._take(cut - self._seg_start)
        segment = self._make(audio, reason, final=False)
        self._speech_in_segment = self._in_speech
        self.on_segment(segment, has_speech)

    def _make(self, audio: NDArray[np.float32], reason: SegmentReason, *, final: bool) -> Segment:
        segment = Segment(
            session_id=self.session_id,
            index=self._index,
            audio=audio,
            start_sample=self._seg_start,
            is_final=final,
            reason=reason,
        )
        self._index += 1
        self._seg_start += audio.size
        self.samples_out += audio.size
        return segment

    def _take(self, n: int) -> NDArray[np.float32]:
        """Take the first ``n`` samples from the buffer (the rest stays for the next segment)."""
        if n <= 0:
            return np.zeros(0, dtype=np.float32)
        buffer = np.concatenate(self._chunks) if len(self._chunks) != 1 else self._chunks[0]
        head, tail = buffer[:n].copy(), buffer[n:]
        self._chunks = [tail] if tail.size else []
        self._buffered = tail.size
        return head

    def _min_energy_cut(self) -> int:
        """Lowest-energy point (20 ms frames) in the last 2 s of the segment."""
        buffer = np.concatenate(self._chunks)
        self._chunks = [buffer]
        region_len = min(self.min_energy_window, buffer.size)
        region_start = buffer.size - region_len
        frame = max(1, self.sample_rate // 50)
        n_frames = region_len // frame
        minimum_frames = 2
        if n_frames < minimum_frames:
            return self._seg_start + buffer.size
        frames = buffer[region_start : region_start + n_frames * frame].reshape(n_frames, frame)
        energy = np.mean(np.square(frames, dtype=np.float64), axis=1)
        best = int(np.argmin(energy))
        offset = region_start + best * frame + frame // 2
        return self._seg_start + max(1, offset)

    def _louder_than_gate(self, audio: NDArray[np.float32]) -> bool:
        block = 512
        for start in range(0, audio.size, block):
            if block_dbfs(audio[start : start + block]) > self.energy_gate_dbfs:
                return True
        return False
