"""Downloads and prepares Portuguese public datasets for STT bench v1 (T3.4).

Each dataset becomes ``data/public/<name>/{audio/*.wav, manifest.csv}`` (16 kHz mono, 16-bit),
in the same format as the ``own_voice`` manifest. ``data/`` is gitignored: **nothing here is
versioned**. Deterministic sample (fixed seed) of ``--n`` clips from the test split.

- ``fleurs_ptbr``: Google FLEURS pt_br (CC BY 4.0), ``google/fleurs`` on Hugging Face.
- ``mls_pt``: Multilingual LibriSpeech Portuguese (CC BY 4.0),
  ``facebook/multilingual_librispeech``.
- Common Voice 26.0 pt-BR and CORAA are not downloaded here: Common Voice left Hugging Face
  (only via Mozilla Data Collective, with no-rehosting terms) and CORAA is CC BY-NC-ND.
  Download them manually into ``data/public/<name>/`` with a ``manifest.csv`` in the same format.

Example::

    uv run python -m whisper_transcriber.bench.prepare_public fleurs_ptbr mls_pt --n 200
"""

from __future__ import annotations

import argparse
import csv
import importlib
import io
import sys
import tarfile
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download

from whisper_transcriber.bench.audio import (
    PUBLIC_DIR,
    SAMPLE_RATE,
    resample,
    write_wav,
)
from whisper_transcriber.bench.results import safe_console

DATASETS = ("fleurs_ptbr", "mls_pt")
DEFAULT_SEED = 1234
FLEURS_REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
MLS_REVISION = "2e83e61823b4c47dcbcb1980bb88601274127609"
HEADER = ["id", "path", "text", "terms", "ends_with_term", "split"]


def _write_manifest(folder: Path, rows: list[list[str]]) -> None:
    with (folder / "manifest.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter=";")
        writer.writerow(HEADER)
        writer.writerows(rows)


def _decode(raw: bytes) -> tuple[np.ndarray, int]:
    importlib.import_module("soundfile")
    sf = sys.modules["soundfile"]

    audio, rate = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return audio.astype(np.float32), int(rate)


def prepare_fleurs(n: int, *, out: Path, seed: int, revision: str = FLEURS_REVISION) -> Path:

    folder = out / "fleurs_ptbr"
    (folder / "audio").mkdir(parents=True, exist_ok=True)
    tsv = hf_hub_download(
        "google/fleurs", "data/pt_br/test.tsv", repo_type="dataset", revision=revision
    )
    texts: dict[str, str] = {}
    with Path(tsv).open(encoding="utf-8", newline="") as handle:
        for row in csv.reader(handle, delimiter="\t"):
            texts[row[1]] = row[2]  # Preserve the transcript's case and punctuation.
    names = sorted(texts)
    sample = np.random.default_rng(seed).choice(len(names), min(n, len(names)), replace=False)
    chosen = {names[index] for index in sample}
    archive = hf_hub_download(
        "google/fleurs", "data/pt_br/audio/test.tar.gz", repo_type="dataset", revision=revision
    )
    rows: list[list[str]] = []
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            name = Path(member.name).name
            if name not in chosen or not member.isfile():
                continue
            clip_stream = tar.extractfile(member)
            if clip_stream is None:
                continue
            with clip_stream:
                audio, rate = _decode(clip_stream.read())
            clip_id = f"fl_{Path(name).stem}"
            write_wav(folder / "audio" / f"{clip_id}.wav", resample(audio, rate, SAMPLE_RATE))
            rows.append([clip_id, f"audio/{clip_id}.wav", texts[name], "", "0", "fleurs_ptbr"])
            if len(rows) == len(chosen):
                break
    _write_manifest(folder, sorted(rows))
    return folder


def prepare_mls(n: int, *, out: Path, seed: int, revision: str = MLS_REVISION) -> Path:
    importlib.import_module("pyarrow.parquet")
    pq = sys.modules["pyarrow.parquet"]

    folder = out / "mls_pt"
    (folder / "audio").mkdir(parents=True, exist_ok=True)
    path = hf_hub_download(
        "facebook/multilingual_librispeech",
        "portuguese/test-00000-of-00001.parquet",
        repo_type="dataset",
        revision=revision,
    )
    table = pq.read_table(path)
    columns = set(table.column_names)
    text_col = "transcript" if "transcript" in columns else "text"
    indices = sorted(
        np.random.default_rng(seed).choice(table.num_rows, min(n, table.num_rows), replace=False)
    )
    rows: list[list[str]] = []
    for index in indices:
        audio = table.column("audio")[index].as_py()
        samples, rate = _decode(audio["bytes"])
        clip_id = f"mls_{index:05d}"
        write_wav(folder / "audio" / f"{clip_id}.wav", resample(samples, rate, SAMPLE_RATE))
        text = str(table.column(text_col)[index].as_py())
        rows.append([clip_id, f"audio/{clip_id}.wav", text, "", "0", "mls_pt"])
    _write_manifest(folder, rows)
    return folder


def main(argv: list[str] | None = None) -> int:
    safe_console()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("datasets", nargs="+", choices=DATASETS)
    parser.add_argument("--n", type=int, default=200, help="clips per dataset (default: 200)")
    parser.add_argument("--out", type=Path, default=PUBLIC_DIR)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)
    if args.n <= 0:
        parser.error("--n must be positive")
    for name in args.datasets:
        prepare = prepare_fleurs if name == "fleurs_ptbr" else prepare_mls
        folder = prepare(args.n, out=args.out, seed=args.seed)
        count = sum(1 for _ in (folder / "audio").glob("*.wav"))
        sys.stdout.write(str(f"{name}: {count} clips in {folder}") + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
