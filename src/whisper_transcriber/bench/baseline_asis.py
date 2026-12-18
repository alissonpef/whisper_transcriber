"""Baseline of the legacy code (``4f9a3f2``, snapshot in ``tests/legacy/_snapshot``).

Runs the original ``AudioAgent`` + ``TranscriptionAgent`` with a ``FakeSoundDevice`` that
delivers the WAV in real time (4096-sample blocks, as in legacy). "stop" happens at the exact
moment the clip ends (+0 ms). Measures stop->text latency, TailAcc/TermAcc/WER, and how many
silence flushes occurred during recording (G1)::

    uv run poe bench baseline --dataset own_voice --model small --device cuda
"""

from __future__ import annotations

import argparse
import importlib
import queue
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from tests.fakes import FakeSoundDevice
from whisper_transcriber.bench.audio import (
    SAMPLE_RATE,
    corpus_language,
    load_manifest,
    read_wav,
)
from whisper_transcriber.bench.metrics import (
    VramSampler,
    percentile,
    rss_mb,
)
from whisper_transcriber.bench.normalize import normalize_text, tail_hit, term_accuracy
from whisper_transcriber.bench.results import (
    REPO_ROOT,
    RESULTS_DIR,
    append_csv,
    run_metadata,
)

FIELDS = (
    "git_sha",
    "date",
    "os",
    "os_version",
    "arch",
    "accel",
    "hardware_id",
    "config_hash",
    "code",
    "dataset",
    "n_clips",
    "model",
    "device",
    "compute_type",
    "wer",
    "cer",
    "term_acc",
    "tail_acc",
    "tail_hits",
    "tail_total",
    "lat_p50_ms",
    "lat_p95_ms",
    "no_text_after_stop",
    "silence_flushes_during_recording",
    "max_len_flushes",
    "samples_lost_ms_mean",
    "vram_peak_mb",
    "ram_peak_mb",
)
CLIP_FIELDS = ("code", "device", "id", "ref", "hyp", "latency_ms", "lost_ms", "flushes")


def load_legacy(log_dir: Path) -> dict[str, Any]:
    config: Any = importlib.import_module("src.config")
    config.LOGS_DIR = log_dir  # Keep legacy logs in the temporary directory.
    return {
        "config": config,
        "audio": importlib.import_module("src.audio_agent"),
        "trans": importlib.import_module("src.transcription_agent"),
    }


def run_clip(legacy: dict[str, Any], model: Any, audio: Any, wait_s: float) -> dict[str, Any]:
    fake_sd = FakeSoundDevice(audio, autoplay=True, realtime=True, pending_on_stop=1)
    legacy["audio"].sd = fake_sd
    audio_q: queue.Queue[Any] = queue.Queue(maxsize=legacy["config"].AUDIO.queue_maxsize)
    results: list[tuple[float, str]] = []
    flushes: list[tuple[float, int]] = []
    agent = legacy["audio"].AudioAgent(audio_q, legacy["config"].AUDIO)
    trans = legacy["trans"].TranscriptionAgent(
        audio_queue=audio_q,
        on_result=lambda text: results.append((time.perf_counter(), text)),
        config=legacy["config"].MODEL,
        model_override=model,
    )
    original_finalize = trans._finalize_segment

    def finalize(buffer: list[Any]) -> None:
        flushes.append((time.perf_counter(), sum(len(b) for b in buffer)))
        original_finalize(buffer)

    trans._finalize_segment = finalize
    trans.start()
    t_start = time.perf_counter()
    agent.start()
    time.sleep(max(0.0, t_start + len(audio) / SAMPLE_RATE - time.perf_counter()))
    t_stop = time.perf_counter()
    agent.stop()
    deadline = t_stop + wait_s
    while time.perf_counter() < deadline:
        time.sleep(0.02)
    trans.stop()

    after = [t for t, _ in results if t >= t_stop]
    flushed_samples = sum(n for _, n in flushes)
    return {
        "hyp": " ".join(text.strip() for _, text in results).strip(),
        "latency_ms": (max(after) - t_stop) * 1000 if after else float("nan"),
        "silence_flushes": sum(1 for t, n in flushes if t < t_stop and n < 20 * SAMPLE_RATE),
        "max_len_flushes": sum(1 for t, n in flushes if t < t_stop and n >= 20 * SAMPLE_RATE),
        "lost_ms": max(0, len(audio) - flushed_samples) * 1000 / SAMPLE_RATE,
    }


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", default="own_voice", choices=("ci_tiny", "synthetic", "own_voice")
    )
    parser.add_argument("--model", default="small")
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--compute-type", default=None)
    parser.add_argument("--wait-s", type=float, default=3.0, help="wait time after stop")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "baseline_asis.csv")
    parser.add_argument("--per-clip", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    sys.path.insert(0, str(REPO_ROOT / "tests" / "legacy" / "_snapshot"))

    importlib.import_module("jiwer")
    jiwer = sys.modules["jiwer"]

    clips = [c for c in load_manifest(args.dataset) if c.text]
    clips = clips[: args.limit] if args.limit else clips
    legacy = load_legacy(Path(tempfile.mkdtemp(prefix="wt-legacy-log-")))
    model_cfg = legacy["config"].MODEL
    model_cfg.language = corpus_language(args.dataset)
    model_cfg.size = args.model
    model_cfg.device = args.device
    model_cfg.compute_type = args.compute_type or ("float16" if args.device == "cuda" else "int8")

    with VramSampler() as vram:
        loader = legacy["trans"].TranscriptionAgent(queue.Queue(), lambda _t: None, model_cfg)
        loader.load_model()
        _size, device, compute_type = loader.get_runtime_details()
        rows = []
        for i, clip in enumerate(clips, 1):
            res = run_clip(legacy, loader._model, read_wav(clip.path), args.wait_s)
            rows.append((clip, res))
            sys.stdout.write(
                str(
                    f"[{i}/{len(clips)}] {clip.id} lat={res['latency_ms']:.0f}ms"
                    f" lost={res['lost_ms']:.0f}ms"
                    f" -> {res['hyp']!r}"
                )
                + "\n"
            )

    lats = [r["latency_ms"] for _, r in rows if r["latency_ms"] == r["latency_ms"]]
    tails = [tail_hit(c.terms[-1], r["hyp"]) for c, r in rows if c.ends_with_term and c.terms]
    config = {"model": args.model, "device": device, "compute_type": compute_type}
    summary = {
        **run_metadata(device, config),
        **config,
        "code": "v1-legacy@4f9a3f2",
        "dataset": args.dataset,
        "n_clips": len(rows),
        "wer": jiwer.wer(
            [normalize_text(c.text) for c, _ in rows], [normalize_text(r["hyp"]) for _, r in rows]
        ),
        "cer": jiwer.cer(
            [normalize_text(c.text) for c, _ in rows], [normalize_text(r["hyp"]) for _, r in rows]
        ),
        "term_acc": term_accuracy([(c.terms, r["hyp"]) for c, r in rows]),
        "tail_acc": sum(tails) / len(tails) if tails else float("nan"),
        "tail_hits": sum(tails),
        "tail_total": len(tails),
        "lat_p50_ms": percentile(lats, 50),
        "lat_p95_ms": percentile(lats, 95),
        "no_text_after_stop": sum(1 for _, r in rows if r["latency_ms"] != r["latency_ms"]),
        "silence_flushes_during_recording": sum(r["silence_flushes"] for _, r in rows),
        "max_len_flushes": sum(r["max_len_flushes"] for _, r in rows),
        "samples_lost_ms_mean": sum(r["lost_ms"] for _, r in rows) / max(1, len(rows)),
        "vram_peak_mb": vram.delta_mb,
        "ram_peak_mb": rss_mb(),
    }
    append_csv(args.out, [summary], FIELDS)
    if args.per_clip:
        append_csv(
            args.per_clip,
            [
                {
                    "code": "v1-legacy",
                    "device": device,
                    "id": c.id,
                    "ref": c.text,
                    "hyp": r["hyp"],
                    "latency_ms": round(r["latency_ms"]),
                    "lost_ms": round(r["lost_ms"]),
                    "flushes": r["silence_flushes"],
                }
                for c, r in rows
            ],
            CLIP_FIELDS,
        )
    sys.stdout.write(
        str(
            {
                k: summary[k]
                for k in (
                    "device",
                    "wer",
                    "term_acc",
                    "tail_hits",
                    "tail_total",
                    "lat_p50_ms",
                    "lat_p95_ms",
                    "silence_flushes_during_recording",
                    "samples_lost_ms_mean",
                    "vram_peak_mb",
                )
            }
        )
        + "\n"
    )
    return 0


if __name__ == "__main__":
    threading.excepthook = lambda a: sys.stdout.write(str(f"thread error: {a.exc_value!r}") + "\n")
    raise SystemExit(main())
