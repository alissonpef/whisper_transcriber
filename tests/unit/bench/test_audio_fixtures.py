"""Validate the checked-in corpus against its manifest and generator."""

import wave

import numpy as np

from whisper_transcriber.bench.audio import SAMPLE_RATE, load_manifest, read_wav
from whisper_transcriber.bench.phrases import CI_TINY, CI_TINY_SILENCE


def test_ci_audio_matches_the_declared_scenarios() -> None:
    clips = load_manifest("ci_tiny")
    speech = {
        clip_id: (text, terms, ends_with_term) for clip_id, text, terms, ends_with_term in CI_TINY
    }
    assert len(clips) == len({clip.id for clip in clips})
    assert {clip.id for clip in clips} == set(speech) | set(CI_TINY_SILENCE)

    noise_levels: dict[str, float] = {}
    for clip in clips:
        with wave.open(str(clip.path), "rb") as recording:
            assert recording.getnchannels() == 1
            assert recording.getsampwidth() == 2
            assert recording.getframerate() == SAMPLE_RATE

        audio = read_wav(clip.path)
        assert audio.size >= SAMPLE_RATE
        if clip.id in speech:
            assert (clip.text, clip.terms, clip.ends_with_term) == speech[clip.id]
            assert 0.05 < float(np.max(np.abs(audio))) < 0.9
        else:
            assert not clip.text and not clip.terms
            noise_levels[clip.id] = float(np.sqrt(np.mean(audio**2)))

    assert 0 < noise_levels["silence_quiet"] < noise_levels["silence_noise"] / 10
    assert noise_levels["silence_noise"] < 0.03
