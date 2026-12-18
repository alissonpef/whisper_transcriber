"""Sanidade dos fakes: os outros testes dependem deles."""

from __future__ import annotations

import sys

import numpy as np
import pytest

from tests.fakes import FakeSoundDevice, ToneWordSTT, tone_words_audio
from whisper_transcriber.stt.base import SttRequest


def test_tone_word_stt_roundtrip() -> None:
    words = ["faz", "o", "merge", "da", "branch"]
    audio = tone_words_audio(words, tail_ms=200)
    assert ToneWordSTT().transcribe(audio, SttRequest()).text == " ".join(words)


def test_tone_word_stt_ignores_too_short_fragment() -> None:
    audio = tone_words_audio(["pytest"], word_ms=60)
    assert ToneWordSTT().transcribe(audio, SttRequest()).text == ""


def test_fake_stream_stop_delivers_pending_blocks() -> None:
    sd = FakeSoundDevice(np.ones(512 * 10, np.float32), pending_on_stop=3)
    received: list[int] = []
    stream = sd.InputStream(
        samplerate=16_000, blocksize=512, callback=lambda d, *_: received.append(len(d))
    )
    stream.start()
    stream.emit(2)
    stream.stop()
    assert len(received) == 5
    assert stream.delivered_samples == 5 * 512


def test_fake_stream_abort_drops_pending() -> None:
    sd = FakeSoundDevice(pending_on_stop=3)
    received: list[int] = []
    stream = sd.InputStream(blocksize=512, callback=lambda d, *_: received.append(len(d)))
    stream.start()
    stream.abort()
    assert received == []


@pytest.mark.parametrize("marker", ["linux", "windows", "macos"])
def test_os_markers_registered(pytestconfig: pytest.Config, marker: str) -> None:
    assert any(m.startswith(f"{marker}:") for m in pytestconfig.getini("markers"))


def test_current_platform_is_supported() -> None:
    assert sys.platform in {"linux", "win32", "darwin"}
