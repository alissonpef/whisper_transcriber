"""Segmenter: endpoint, cut by max_len, stop, and sample invariant (RF-02/03/04)."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray

from tests.fakes import SAMPLE_RATE, tone_words_audio
from whisper_transcriber.audio.endpointing import EndpointEvent, energy_endpointer
from whisper_transcriber.audio.segmenter import Segmenter, SegmenterSettings
from whisper_transcriber.stt.base import Segment

BLOCK = 512


def ms(n: int) -> int:
    return SAMPLE_RATE * n // 1000


class Collector:
    def __init__(self) -> None:
        self.segments: list[Segment] = []
        self.has_speech: list[bool] = []

    def __call__(self, segment: Segment, has_speech: bool) -> None:
        self.segments.append(segment)
        self.has_speech.append(has_speech)


def make(
    collector: Collector,
    *,
    endpoint_silence_ms: int = 700,
    min_speech_ms: int = 250,
    max_segment_s: float = 25.0,
) -> Segmenter:
    endpointer = energy_endpointer(
        endpoint_silence_ms=endpoint_silence_ms,
        min_speech_ms=min_speech_ms,
    )
    settings = SegmenterSettings(max_segment_s=max_segment_s)
    return Segmenter("s1", endpointer=endpointer, on_segment=collector, settings=settings)


def feed_all(segmenter: Segmenter, audio: NDArray[np.float32], block: int = BLOCK) -> None:
    for start in range(0, audio.size, block):
        segmenter.feed(audio[start : start + block])


def speech(seconds: float, freq: float = 300.0, amplitude: float = 0.3) -> NDArray[np.float32]:
    t = np.arange(int(SAMPLE_RATE * seconds), dtype=np.float32) / SAMPLE_RATE
    return (amplitude * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def silence(seconds: float) -> NDArray[np.float32]:
    return np.zeros(int(SAMPLE_RATE * seconds), dtype=np.float32)


def test_endpoint_after_silence_flushes_segment() -> None:
    collector = Collector()
    seg = make(collector)
    first = tone_words_audio(["roda", "pytest"], lead_ms=200)
    feed_all(seg, np.concatenate([first, silence(1.0)]))

    # o 1º segmento sai durante a gravação, sem esperar o stop
    assert len(collector.segments) == 1
    s = collector.segments[0]
    assert s.reason == "endpoint" and not s.is_final and s.index == 0
    assert collector.has_speech[0] is True
    speech_end = first.size
    # corte dentro do silêncio: depois do fim da fala, antes de endpoint_silence_ms
    assert speech_end <= s.audio.size <= speech_end + ms(700)
    assert np.array_equal(s.audio, np.concatenate([first, silence(1.0)])[: s.audio.size])


def test_endpoint_needs_configured_silence() -> None:
    collector = Collector()
    seg = make(collector, endpoint_silence_ms=700)
    # pausas de 500 ms entre palavras não fecham segmento
    audio = np.concatenate([speech(0.5), silence(0.5), speech(0.5), silence(0.5), speech(0.5)])
    feed_all(seg, audio)
    assert collector.segments == []
    final = seg.finish()
    assert final.audio.size == audio.size


def test_continuous_speech_forces_cut_at_max_segment() -> None:
    collector = Collector()
    seg = make(collector, max_segment_s=5.0)
    # fala contínua com um "vale" de energia em 4,2 s (dentro dos últimos 2 s antes de 5 s)
    audio = speech(6.0)
    dip = slice(ms(4200), ms(4240))
    audio[dip] *= 0.01
    feed_all(seg, audio)

    assert collector.segments, "continuous speech must be cut at max_segment_s"
    first = collector.segments[0]
    assert first.reason == "max_len"
    assert first.audio.size <= SAMPLE_RATE * 5 + BLOCK
    # o corte cai no vale de energia, não no limite cego de 5 s
    assert ms(4200) <= first.audio.size <= ms(4240)
    assert collector.has_speech[0] is True


def test_max_len_cut_without_dip_stays_in_last_two_seconds() -> None:
    collector = Collector()
    seg = make(collector, max_segment_s=3.0)
    rng = np.random.default_rng(7)
    audio = (0.2 * rng.standard_normal(SAMPLE_RATE * 4)).astype(np.float32)
    feed_all(seg, audio)
    cut = collector.segments[0].audio.size
    assert SAMPLE_RATE * 1 <= cut <= SAMPLE_RATE * 3 + BLOCK


@pytest.mark.parametrize("block", [512, 480, 1024, 333])
def test_no_samples_lost_across_segments(block: int) -> None:
    collector = Collector()
    seg = make(collector, max_segment_s=4.0)
    rng = np.random.default_rng(block)
    parts = []
    for _ in range(6):
        parts.append(speech(float(rng.uniform(0.3, 5.0)), freq=float(rng.uniform(200, 900))))
        parts.append(silence(float(rng.uniform(0.1, 1.5))))
    audio = np.concatenate(parts)
    feed_all(seg, audio, block=block)
    seg.finish()

    segments = collector.segments
    assert seg.samples_in == seg.samples_out == audio.size
    assert sum(s.audio.size for s in segments) == audio.size
    assert [s.index for s in segments] == list(range(len(segments)))
    offset = 0
    for s in segments:
        assert s.start_sample == offset
        offset += s.audio.size
    assert np.array_equal(np.concatenate([s.audio for s in segments]), audio)
    assert [s.is_final for s in segments] == [False] * (len(segments) - 1) + [True]
    assert {s.reason for s in segments[:-1]} <= {"endpoint", "max_len"}
    assert len(segments) > 3  # houve cortes por endpoint e por max_len


def test_final_segment_emitted_on_stop_even_without_endpoint() -> None:
    collector = Collector()
    seg = make(collector)
    # a última palavra termina junto com o stop: nenhum silêncio depois dela
    audio = tone_words_audio(["roda", "pytest", "no", "container"], lead_ms=100)
    feed_all(seg, audio)
    assert collector.segments == []

    final = seg.finish()
    assert collector.segments == [final]
    assert final.is_final and final.reason == "stop"
    assert collector.has_speech == [True]
    assert np.array_equal(final.audio, audio)


def test_final_segment_without_speech_is_flagged() -> None:
    collector = Collector()
    seg = make(collector)
    feed_all(seg, np.concatenate([speech(1.0), silence(1.5)]))
    seg.finish()
    assert [s.reason for s in collector.segments] == ["endpoint", "stop"]
    assert collector.has_speech == [True, False]  # o resto é só silêncio


def test_final_segment_emitted_when_empty() -> None:
    collector = Collector()
    seg = make(collector)
    final = seg.finish()
    assert final.audio.size == 0 and final.is_final
    with pytest.raises(RuntimeError):
        seg.feed(silence(0.1))
    with pytest.raises(RuntimeError):
        seg.finish()


def test_short_click_is_not_speech() -> None:
    collector = Collector()
    seg = make(collector, min_speech_ms=250)
    feed_all(seg, np.concatenate([silence(0.5), speech(0.06), silence(2.0)]))
    assert collector.segments == []  # estalo de 60 ms não abre fala nem fecha segmento


def test_endpoint_cut_uses_event_position() -> None:
    class ScriptedEndpointer:
        def __init__(self) -> None:
            self.fed = 0

        def feed(self, block: NDArray[np.float32]) -> list[EndpointEvent]:
            self.fed += block.size
            if self.fed == BLOCK * 10:
                return [EndpointEvent("speech_start", 0)]
            if self.fed == BLOCK * 40:
                return [EndpointEvent("speech_end", BLOCK * 20)]
            return []

        def reset(self) -> None:
            self.fed = 0

    collector = Collector()
    seg = Segmenter("s", endpointer=ScriptedEndpointer(), on_segment=collector)
    feed_all(seg, speech(BLOCK * 50 / SAMPLE_RATE))
    assert collector.segments[0].audio.size == BLOCK * 20 + ms(300)
