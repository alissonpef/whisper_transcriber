"""Records the ``own_voice`` subset (50 clips) using the user's real microphone.

The WAVs are stored in ``data/own_voice/`` (outside git); the local manifest stays alongside
them and a separate SHA-256 manifest is written to ``data/own_voice/hashes.csv``
(outside Git)::

    uv run poe bench record-fixtures                 # record missing clips
    uv run poe bench record-fixtures --only tt007    # re-record one clip
    uv run poe bench record-fixtures --device "USB"  # choose microphone by name/index
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import sys
import threading
from pathlib import Path

import numpy as np

from whisper_transcriber.bench.audio import (
    OWN_VOICE_DIR,
    SAMPLE_RATE,
    write_wav,
)
from whisper_transcriber.bench.phrases import Phrase
from whisper_transcriber.bench.results import sha256_file

FIELDS = ("id", "path", "text", "terms", "ends_with_term", "split", "sha256")
HASH_MANIFEST = OWN_VOICE_DIR / "hashes.csv"


def record_until_enter(device: str | int | None) -> np.ndarray:
    sd = importlib.import_module("sounddevice")

    blocks: list[np.ndarray] = []
    done = threading.Event()

    def callback(indata: np.ndarray, _frames: int, _time: object, status: object) -> None:
        if status:
            sys.stdout.write(str(f"  [audio warning: {status}]") + "\n")
        blocks.append(indata[:, 0].copy())

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        blocksize=512,
        device=device,
        callback=callback,
    ):
        input("  recording... Press Enter to stop ")
        done.set()
    return np.concatenate(blocks) if blocks else np.zeros(0, np.float32)


def write_manifests() -> None:
    rows = []
    for clip_id, text, terms, ends in phrases():
        wav = OWN_VOICE_DIR / f"{clip_id}.wav"
        if wav.exists():
            rows.append(
                {
                    "id": clip_id,
                    "path": f"{clip_id}.wav",
                    "text": text,
                    "terms": "|".join(terms),
                    "ends_with_term": "1" if ends else "0",
                    "split": "own_voice",
                    "sha256": sha256_file(wav),
                }
            )
    for path, fields in (
        (OWN_VOICE_DIR / "manifest.csv", FIELDS),
        (HASH_MANIFEST, ("id", "text", "sha256")),
    ):
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, delimiter=";", extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
    sys.stdout.write(
        str(f"{len(rows)} clips in manifest ({OWN_VOICE_DIR / 'manifest.csv'})") + "\n"
    )


def phrases() -> list[Phrase]:
    path = (
        Path(__file__).resolve().parents[1] / "_data" / "pt-BR" / "benchmark-recording-phrases.json"
    )
    rows = json.loads(path.read_text(encoding="utf-8"))
    return [(clip_id, text, tuple(terms), ends) for clip_id, text, terms, ends in rows]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="*", default=None, help="ids to (re-)record")
    parser.add_argument("--device", default=None, help="partial name or index of microphone")
    args = parser.parse_args(argv)
    device: str | int | None = int(args.device) if (args.device or "").isdigit() else args.device

    OWN_VOICE_DIR.mkdir(parents=True, exist_ok=True)
    todo = [
        p
        for p in phrases()
        if (args.only and p[0] in args.only)
        or (not args.only and not (OWN_VOICE_DIR / f"{p[0]}.wav").exists())
    ]
    sys.stdout.write(
        str(f"{len(todo)} phrases to record. Speak naturally, at your normal pace.") + "\n"
    )
    for i, (clip_id, text, _terms, _ends) in enumerate(todo, 1):
        sys.stdout.write(str(f'\n[{i}/{len(todo)}] {clip_id}: "{text}"') + "\n")
        if input("  Press Enter to record (s = skip, q = quit) ").strip().lower() in {"s", "q"}:
            continue
        audio = record_until_enter(device)
        write_wav(OWN_VOICE_DIR / f"{clip_id}.wav", audio)
        sys.stdout.write(str(f"  ok ({len(audio) / SAMPLE_RATE:.1f} s)") + "\n")
    write_manifests()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
