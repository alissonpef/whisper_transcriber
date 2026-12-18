"""Read benchmark corpora and convert recordings to the STT sample format."""

from __future__ import annotations

import csv
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from whisper_transcriber.bench.results import REPO_ROOT

FIXTURES_AUDIO = REPO_ROOT / "tests" / "fixtures" / "audio"


OWN_VOICE_DIR = REPO_ROOT / "data" / "own_voice"


PUBLIC_DIR = REPO_ROOT / "data" / "public"


PUBLIC_DATASETS = ("fleurs_ptbr", "mls_pt")


SAMPLE_RATE = 16_000
PCM16_BYTES = 2


@dataclass(frozen=True, slots=True)
class Clip:
    id: str
    path: Path
    text: str
    terms: tuple[str, ...]
    ends_with_term: bool
    split: str


def corpus_language(dataset: str) -> str:
    """Return the expected language for a built-in benchmark corpus."""
    return "en" if dataset in {"ci_tiny", "synthetic"} else "pt"


def load_manifest(dataset: str) -> list[Clip]:
    """``ci_tiny`` | ``synthetic`` (versioned fixtures), ``own_voice``, or a public dataset
    (``fleurs_ptbr``, ``mls_pt``; ``data/``, local and gitignored)."""
    if dataset == "synthetic":
        dataset = "ci_tiny"
    local = dataset == "own_voice" or dataset in PUBLIC_DATASETS
    if dataset == "own_voice":
        manifest, base = OWN_VOICE_DIR / "manifest.csv", OWN_VOICE_DIR
    elif dataset in PUBLIC_DATASETS:
        manifest, base = PUBLIC_DIR / dataset / "manifest.csv", PUBLIC_DIR / dataset
    else:
        manifest, base = FIXTURES_AUDIO / "manifest.csv", FIXTURES_AUDIO
    if not manifest.exists():
        raise SystemExit(f"Manifest not found: {manifest}")
    clips: list[Clip] = []
    with manifest.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter=";"):
            if not local and row["split"] != dataset:
                continue
            clips.append(
                Clip(
                    id=row["id"],
                    path=base / row["path"],
                    text=row["text"],
                    terms=tuple(t for t in row["terms"].split("|") if t),
                    ends_with_term=row["ends_with_term"] == "1",
                    split=row["split"],
                )
            )
    return clips


def read_wav(path: Path) -> NDArray[np.float32]:

    with wave.open(str(path), "rb") as wav:
        if wav.getsampwidth() != PCM16_BYTES or wav.getnchannels() != 1:
            raise ValueError(f"{path}: expected PCM16 mono")
        rate = wav.getframerate()
        frames = wav.readframes(wav.getnframes())
    audio = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    return audio if rate == SAMPLE_RATE else resample(audio, rate, SAMPLE_RATE)


def write_wav(path: Path, audio: NDArray[np.float32], rate: int = SAMPLE_RATE) -> None:

    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(np.round(audio * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(PCM16_BYTES)
        wav.setframerate(rate)
        wav.writeframes(pcm.tobytes())


def resample(audio: NDArray[np.float32], src_rate: int, dst_rate: int) -> NDArray[np.float32]:
    """Band-limited FFT resampling (equivalent to ``scipy.signal.resample``)."""
    if src_rate == dst_rate or len(audio) == 0:
        return audio.astype(np.float32)
    n_out = round(len(audio) * dst_rate / src_rate)
    spectrum = np.fft.rfft(audio.astype(np.float64))
    n_bins = n_out // 2 + 1
    if n_bins <= len(spectrum):
        spectrum = spectrum[:n_bins]
    else:
        spectrum = np.concatenate([spectrum, np.zeros(n_bins - len(spectrum), complex)])
    out = np.fft.irfft(spectrum, n=n_out) * (n_out / len(audio))
    return out.astype(np.float32)
