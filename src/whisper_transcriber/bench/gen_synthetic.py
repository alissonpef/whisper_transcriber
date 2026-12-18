"""Generate the five English speech clips and two noise controls for CI.

Use a local Piper voice and write mono 16 kHz PCM16 audio and its manifest.
The synthesis model stays outside the repository.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from whisper_transcriber.bench.audio import (
    FIXTURES_AUDIO,
    SAMPLE_RATE,
    resample,
    write_wav,
)
from whisper_transcriber.bench.phrases import CI_TINY, CI_TINY_SILENCE, Phrase
from whisper_transcriber.paths import resolve_paths

PAD_MS = 120
SEED = 20261213
MANIFEST_FIELDS = ("id", "path", "text", "terms", "ends_with_term", "split")


def default_voice_path(voice: str) -> Path:

    return resolve_paths().voices_dir / f"{voice}.onnx"


def trim_silence(audio: NDArray[np.float32], threshold: float = 0.01) -> NDArray[np.float32]:
    """Trim leading/trailing silence while leaving ``PAD_MS`` of margin."""
    loud = np.flatnonzero(np.abs(audio) > threshold)
    if loud.size == 0:
        return audio
    pad = SAMPLE_RATE * PAD_MS // 1000
    start = max(0, int(loud[0]) - pad)
    end = min(len(audio), int(loud[-1]) + pad)
    return audio[start:end]


class _VoiceSettings(Protocol):
    @property
    def sample_rate(self) -> int: ...


class _PiperChunk(Protocol):
    @property
    def audio_int16_array(self) -> NDArray[np.int16]: ...


class _PiperVoice(Protocol):
    @property
    def config(self) -> _VoiceSettings: ...

    def synthesize(self, text: str, /, **_options: object) -> Iterable[_PiperChunk]: ...


def synthesize(
    voice: _PiperVoice, text: str, length_scale: float, *, volume: float = 1.0
) -> NDArray[np.float32]:
    importlib.import_module("piper_tts")
    SynthesisConfig = sys.modules["piper_tts"].SynthesisConfig

    config = SynthesisConfig(length_scale=length_scale, volume=volume)
    chunks = [c.audio_int16_array for c in voice.synthesize(text, syn_config=config)]
    rate = voice.config.sample_rate
    audio = np.concatenate(chunks).astype(np.float32) / 32768.0
    return trim_silence(resample(audio, rate, SAMPLE_RATE))


def silence_clips(rng: np.random.Generator) -> dict[str, NDArray[np.float32]]:
    n = SAMPLE_RATE * 2
    quiet = (rng.standard_normal(n) * 10 ** (-70 / 20)).astype(np.float32)  # ~ -70 dBFS
    noise = (rng.standard_normal(n) * 10 ** (-35 / 20)).astype(np.float32)  # ~ -35 dBFS
    names = dict(zip(("quiet", "noise"), (quiet, noise), strict=True))
    return {name: names[name.removeprefix("silence_")] for name in CI_TINY_SILENCE}


def _row(phrase: Phrase, split: str, folder: str) -> dict[str, str]:
    clip_id, text, terms, ends = phrase
    return {
        "id": clip_id,
        "path": f"{folder}/{clip_id}.wav",
        "text": text,
        "terms": "|".join(terms),
        "ends_with_term": "1" if ends else "0",
        "split": split,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--voice", default="en_US-libritts_r-medium")
    parser.add_argument("--voice-path", type=Path, default=None)
    parser.add_argument("--length-scale", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out", type=Path, default=FIXTURES_AUDIO)
    args = parser.parse_args(argv)

    PiperVoice = importlib.import_module("piper_tts").PiperVoice

    voice_path = args.voice_path or default_voice_path(args.voice)
    if not voice_path.exists():
        sys.stdout.write(
            str(f"Voice not found: {voice_path}. Run: wt tts download {args.voice}") + "\n"
        )
        return 3
    voice = PiperVoice.load(voice_path)
    rows: list[dict[str, str]] = []

    for phrase in CI_TINY:
        # Leave headroom before Piper converts the waveform to PCM16.
        audio = synthesize(voice, phrase[1], args.length_scale, volume=0.8)
        write_wav(args.out / "ci_tiny" / f"{phrase[0]}.wav", audio)
        rows.append(_row(phrase, "ci_tiny", "ci_tiny"))

    rng = np.random.default_rng(args.seed)
    for name, audio in silence_clips(rng).items():
        write_wav(args.out / "ci_tiny" / f"{name}.wav", audio)
        rows.append(
            {
                "id": name,
                "path": f"ci_tiny/{name}.wav",
                "text": "",
                "terms": "",
                "ends_with_term": "0",
                "split": "ci_tiny",
            }
        )

    with (args.out / "manifest.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=MANIFEST_FIELDS, delimiter=";", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)

    total_kb = sum(f.stat().st_size for f in args.out.rglob("*") if f.is_file()) // 1024
    sys.stdout.write(str(f"{len(rows)} clips written to {args.out} ({total_kb} KB)") + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
