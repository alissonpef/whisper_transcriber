"""Streaming speech: LLM → sentences → TTS → speaker (RF-20, RF-21)."""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator

import numpy as np
import pytest

from tests.fakes import FakeLLM, FakeSoundDevice, FakeTTS
from whisper_transcriber.audio.playback import (
    PlaybackUnavailable,
    SoundDevicePlayer,
    resolve_output_device,
)
from whisper_transcriber.llm.base import ChatMessage
from whisper_transcriber.tts.base import AudioChunk
from whisper_transcriber.tts.sentences import SentenceSplitter
from whisper_transcriber.tts.speaker import Speaker

ANSWER = ["A pod ", "is the smallest ", "unit. ", "It groups ", "containers. ", "End", "."]


def run_answer(llm: FakeLLM, speaker: Speaker, cancel: threading.Event) -> float:
    """What ``llm-worker`` does: deltas → sentences → ``say``. Returns when the LLM finishes."""
    splitter = SentenceSplitter()
    stream = llm.stream(
        [ChatMessage("user", "what is a pod?")], max_tokens=300, temperature=0.3, cancel=cancel
    )
    for delta in stream:
        for sentence in splitter.feed(delta):
            speaker.say(sentence)
    for sentence in splitter.flush():
        speaker.say(sentence)
    llm_done = time.perf_counter()
    speaker.finish()
    return llm_done


def test_first_sentence_spoken_before_llm_finishes() -> None:
    sd = FakeSoundDevice(realtime_output=True)
    tts = FakeTTS()
    llm = FakeLLM(ANSWER, delay_s=0.05)  # ~350 ms gerando
    cancel = threading.Event()
    speaker = Speaker(tts, SoundDevicePlayer(sd_module=sd), cancel).start()

    llm_done = run_answer(llm, speaker, cancel)
    assert speaker.wait(5)

    assert [s for s, _ in tts.sentences] == [
        "A pod is the smallest unit.",
        "It groups containers.",
        "End.",
    ]
    first_synth = tts.sentences[0][1]
    assert sd.first_write_at is not None
    assert first_synth < llm_done and sd.first_write_at < llm_done  # Already speaking.
    assert speaker.first_audio_at is not None and speaker.first_audio_at < llm_done
    assert speaker.sentences_spoken == 3 and speaker.error is None
    stream = sd.output_streams[0]
    assert len(sd.output_streams) == 1  # Single OutputStream for the entire answer.
    assert stream.kwargs["samplerate"] == 22_050 and stream.kwargs["dtype"] == "int16"
    assert sum(len(w) for w in stream.written) == 3 * 2205
    assert stream.closed and not stream.aborted


def test_cancel_stops_speech_quickly() -> None:
    sd = FakeSoundDevice(realtime_output=True)
    tts = FakeTTS(samples_per_sentence=22_050 * 3)  # 3 s por frase
    cancel = threading.Event()
    speaker = Speaker(tts, SoundDevicePlayer(sd_module=sd), cancel).start()
    speaker.say("A very long sentence.")
    speaker.say("Another sentence that must not play.")
    deadline = time.perf_counter() + 2
    while sd.first_write_at is None and time.perf_counter() < deadline:
        time.sleep(0.005)
    time.sleep(0.1)

    started = time.perf_counter()
    cancel.set()
    assert speaker.wait(1)
    elapsed_ms = (time.perf_counter() - started) * 1000
    assert elapsed_ms <= 200  # RF-21
    stream = sd.output_streams[0]
    assert stream.aborted and stream.closed
    assert sum(len(w) for w in stream.written) < 22_050  # Stopped at the start of sentence 1.
    assert [s for s, _ in tts.sentences] == ["A very long sentence."]


def test_tts_failure_is_reported_not_raised() -> None:
    class BrokenTTS(FakeTTS):
        def synthesize(self, sentence: str) -> Iterator[AudioChunk]:
            raise RuntimeError("onnx broke")
            yield  # pragma: no cover

    cancel = threading.Event()
    speaker = Speaker(BrokenTTS(), SoundDevicePlayer(sd_module=FakeSoundDevice()), cancel)
    speaker.start().say("Hi.")
    speaker.finish()
    assert speaker.wait(2)
    assert isinstance(speaker.error, RuntimeError)


def test_markdown_only_sentences_are_not_spoken() -> None:
    tts = FakeTTS()
    speaker = Speaker(tts, SoundDevicePlayer(sd_module=FakeSoundDevice()), threading.Event())
    speaker.start()
    for sentence in ("---", "**Done.**", "   "):
        speaker.say(sentence)
    speaker.finish()
    assert speaker.wait(2)
    assert [s for s, _ in tts.sentences] == ["Done."]


def test_player_reopens_on_sample_rate_change() -> None:
    sd = FakeSoundDevice()
    chunks = [
        AudioChunk(np.ones(100, np.int16), 22_050),
        AudioChunk(np.ones(100, np.int16), 16_000),
    ]
    SoundDevicePlayer(sd_module=sd).play(chunks, threading.Event())
    assert [s.kwargs["samplerate"] for s in sd.output_streams] == [22_050, 16_000]
    assert all(s.closed for s in sd.output_streams)


def test_player_with_no_chunks_opens_nothing() -> None:
    sd = FakeSoundDevice()
    SoundDevicePlayer(sd_module=sd).play([], threading.Event())
    assert sd.output_streams == []


def test_resolve_output_device() -> None:
    class Devices:
        def query_devices(self) -> list[dict[str, object]]:
            return [
                {"name": "USB Microphone", "max_output_channels": 0},
                {"name": "Speakers (Realtek)", "max_output_channels": 2},
            ]

    sd = Devices()
    assert resolve_output_device(sd, "") is None
    assert resolve_output_device(sd, "3") == 3
    assert resolve_output_device(sd, "realtek") == 1
    with pytest.raises(PlaybackUnavailable):
        resolve_output_device(sd, "microphone")  # Exists, but is not an output device.
