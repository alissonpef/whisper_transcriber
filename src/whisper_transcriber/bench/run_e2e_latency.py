"""End-to-end latency (Section 6.2): stop -> pasted text (RNF-01/02) and endpoint -> partial
(RNF-03), using the app's real pipeline with a fake real-time microphone.

The WAV is delivered in 512-sample blocks every 32 ms; stop is simulated at the end of the clip
(+0 ms). Dictated text is never recorded: the CSV only contains lengths, timings, and counters.

Examples::

    uv run poe bench latency --dataset own_voice --device cuda --runs 30 \
        --out artifacts/benchmarks/e2e_fase1_linux.csv
    uv run poe bench latency --dataset own_voice --device cpu --model small \
        --compute-type int8 --runs 30
    uv run poe bench latency --dataset own_voice --device cuda --mode partial

``--real-injector`` actually pastes into the focused window (manual, ``desktop``): open an empty
text editor before running.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from tests.fakes import FakeClipboard, FakeSoundDevice
from whisper_transcriber.audio.capture import SoundDeviceCapture
from whisper_transcriber.bench.audio import (
    SAMPLE_RATE,
    corpus_language,
    load_manifest,
    read_wav,
)
from whisper_transcriber.bench.metrics import percentile
from whisper_transcriber.bench.results import (
    RESULTS_DIR,
    append_csv,
    run_metadata,
    safe_console,
)
from whisper_transcriber.config import EXAMPLE_GLOSSARY, Config
from whisper_transcriber.desktop.base import PasteMethod
from whisper_transcriber.desktop.factory import select_backends
from whisper_transcriber.desktop.injector import Injector, InjectorOptions
from whisper_transcriber.desktop.notify import LogNotifier
from whisper_transcriber.pipelines.dictation import DictationHooks, DictationPipeline
from whisper_transcriber.stt.faster_whisper_stt import FasterWhisperSTT
from whisper_transcriber.stt.glossary import load_glossary

LEAD_S = 0.3  # Silence between the shortcut and the start of speech.
PARTIAL_TAIL_S = 2.0  # Silence after speech in partial mode (endpoint = 700 ms).

FIELDS = (
    "git_sha",
    "date",
    "os",
    "os_version",
    "arch",
    "accel",
    "hardware_id",
    "config_hash",
    "dataset",
    "mode",
    "model",
    "device",
    "compute_type",
    "injector",
    "run",
    "clip_id",
    "audio_s",
    "latency_ms",
    "finalize_ms",
    "stt_ms",
    "segments",
    "dropped_blocks",
    "samples_in",
    "samples_out",
    "samples_ok",
    "text_chars",
    "pasted",
)
SUMMARY_FIELDS = (
    "git_sha",
    "date",
    "os",
    "os_version",
    "arch",
    "accel",
    "hardware_id",
    "config_hash",
    "dataset",
    "mode",
    "model",
    "device",
    "compute_type",
    "injector",
    "runs",
    "lat_p50_ms",
    "lat_p95_ms",
    "lat_max_ms",
    "dropped_blocks_total",
    "samples_ok_pct",
    "empty_results",
)


class TimedPaste:
    """Fake paste backend: records the timestamp when the keystroke would be sent."""

    name: PasteMethod = "none"

    def __init__(self) -> None:
        self.sent_at: float | None = None

    def available(self) -> bool:
        return True

    def send(self, _combo: str, /) -> None:
        self.sent_at = time.perf_counter()


class TimedRealPaste:
    """Wraps the real backend and records the timestamp right after sending the keystroke."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.name = inner.name
        self.sent_at: float | None = None

    def available(self) -> bool:
        return bool(self.inner.available())

    def send(self, combo: str) -> None:
        self.inner.send(combo)
        self.sent_at = time.perf_counter()

    def __getattr__(self, item: str) -> Any:  # remember_target/precheck no Windows
        return getattr(self.inner, item)


@dataclass(slots=True)
class LatencyHarness:
    pipeline: DictationPipeline
    injector: Injector
    paste: TimedPaste | TimedRealPaste | None
    partials: list[float]


def build(args: argparse.Namespace) -> LatencyHarness:

    cfg = Config()
    cfg.app.language = corpus_language(args.dataset)
    if cfg.app.language == "en":
        cfg.stt.style_prompt = ""
    cfg.stt.model = args.model
    cfg.stt.device = args.device
    cfg.stt.compute_type = args.compute_type or ("float16" if args.device == "cuda" else "int8")
    cfg.stt.cpu_fallback = False  # Measure the requested device.
    cfg.stt.cuda_dll_dirs = list(args.cuda_dll_dir or [])

    paste: TimedPaste | TimedRealPaste | None
    if args.real_injector:
        real = select_backends(cfg).injector
        if not isinstance(real, Injector):
            raise TypeError(f"Expected Injector backend, got {type(real).__name__}")
        paste = TimedRealPaste(real.paste) if real.paste is not None else None
        injector = Injector(
            real.clipboard,
            paste,
            LogNotifier(),
            options=InjectorOptions(paste_combo=cfg.effective_paste_combo, restore_clipboard=False),
        )
    else:
        paste = TimedPaste()
        injector = Injector(
            FakeClipboard(), paste, LogNotifier(), options=InjectorOptions(restore_clipboard=False)
        )

    partials: list[float] = []
    pipeline = DictationPipeline(
        cfg,
        stt=FasterWhisperSTT(cfg.stt, os_name=cfg.os_name),
        capture=SoundDeviceCapture(),  # Replaced by the fixture capture for each run.
        glossary=load_glossary(args.glossary_path or EXAMPLE_GLOSSARY),
        hooks=DictationHooks(on_partial=lambda _text: partials.append(time.perf_counter())),
    )
    pipeline.prepare()
    return LatencyHarness(pipeline, injector, paste, partials)


def run_once(harness: LatencyHarness, audio: np.ndarray, mode: str) -> dict[str, Any]:

    pipeline, injector, paste, partials = (
        harness.pipeline,
        harness.injector,
        harness.paste,
        harness.partials,
    )

    lead = np.zeros(int(LEAD_S * SAMPLE_RATE), np.float32)
    parts = [lead, audio]
    if mode == "partial":
        parts.append(np.zeros(int(PARTIAL_TAIL_S * SAMPLE_RATE), np.float32))
    stream = np.concatenate(parts)
    speech_end_s = (lead.size + audio.size) / SAMPLE_RATE

    sd = FakeSoundDevice(stream, autoplay=True, realtime=True, pending_on_stop=2)
    pipeline.capture = SoundDeviceCapture(sd_module=sd)
    partials.clear()
    if paste is not None:
        paste.sent_at = None
    injector.begin_session()
    t0 = time.perf_counter()
    pipeline.start()
    if not sd.exhausted.wait(timeout=stream.size / SAMPLE_RATE + 30):
        raise RuntimeError("fake microphone did not finish")
    t_stop = time.perf_counter()
    result = pipeline.stop(timeout_s=60)
    injected = injector.inject(result.text)

    if mode == "partial":
        latency = (partials[0] - (t0 + speech_end_s)) * 1000 if partials else float("nan")
    else:
        latency = (paste.sent_at - t_stop) * 1000 if paste and paste.sent_at else float("nan")
    return {
        "audio_s": round(audio.size / SAMPLE_RATE, 3),
        "latency_ms": round(latency, 1),
        "finalize_ms": result.finalize_ms,
        "stt_ms": result.stt_ms,
        "segments": result.segments,
        "dropped_blocks": result.dropped_blocks,
        "samples_in": result.samples_captured,
        "samples_out": result.samples_segmented,
        "samples_ok": int(result.samples_ok),
        "text_chars": len(result.text),
        "pasted": int(injected.pasted),
    }


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "--dataset", default="own_voice", choices=("ci_tiny", "synthetic", "own_voice")
    )
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--model", default="small")
    parser.add_argument("--compute-type", default=None, help="default: float16 (cuda) / int8 (cpu)")
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--mode", default="final", choices=("final", "partial"))
    parser.add_argument("--glossary-path", type=Path, default=None)
    parser.add_argument("--cuda-dll-dir", action="append", help="[W] folder with cublas64_12.dll")
    parser.add_argument("--real-injector", action="store_true", help="actually paste (manual)")
    parser.add_argument("--out", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    safe_console()

    clips = [c for c in load_manifest(args.dataset) if c.text]
    if not clips:
        raise SystemExit(f"dataset {args.dataset} has no speech clips")
    if args.real_injector:
        sys.stdout.write(
            "--real-injector: text will be pasted into the focused window in 5 s..." + "\n"
        )
        time.sleep(5)

    harness = build(args)
    runtime = harness.pipeline.stt.runtime
    config = {
        "model": args.model,
        "device": runtime.device,
        "compute_type": runtime.compute_type,
        "mode": args.mode,
        "injector": harness.injector.method,
    }
    meta = {**run_metadata(runtime.device, config), "dataset": args.dataset, **config}
    out = args.out or RESULTS_DIR / f"e2e_{time.strftime('%Y%m%d')}_{meta['os']}.csv"

    rows: list[dict[str, Any]] = []
    for i in range(args.runs):
        clip = clips[i % len(clips)]
        row = {**meta, "run": i + 1, "clip_id": clip.id}
        row.update(run_once(harness, read_wav(clip.path), args.mode))
        rows.append(row)
        sys.stdout.write(str(f"[{i + 1:>3}/{args.runs}] {clip.id}: {row['latency_ms']} ms") + "\n")
    append_csv(out, rows, FIELDS)

    lat = [r["latency_ms"] for r in rows if r["latency_ms"] == r["latency_ms"]]  # Exclude NaN.
    summary = {
        **meta,
        "runs": len(rows),
        "lat_p50_ms": round(percentile(lat, 50), 1),
        "lat_p95_ms": round(percentile(lat, 95), 1),
        "lat_max_ms": round(max(lat), 1) if lat else float("nan"),
        "dropped_blocks_total": sum(r["dropped_blocks"] for r in rows),
        "samples_ok_pct": round(100 * sum(r["samples_ok"] for r in rows) / len(rows), 1),
        "empty_results": len(rows) - len(lat),
    }
    append_csv(out.with_name(out.stem + "_summary.csv"), [summary], SUMMARY_FIELDS)
    label = "endpoint->partial" if args.mode == "partial" else "stop->pasted"
    sys.stdout.write(
        str(
            f"{args.dataset} {args.model} {runtime.device}/{runtime.compute_type} {label}: "
            f"p50={summary['lat_p50_ms']} ms p95={summary['lat_p95_ms']} ms "
            f"max={summary['lat_max_ms']} ms dropped={summary['dropped_blocks_total']} "
            f"samples_ok={summary['samples_ok_pct']}% empty={summary['empty_results']}"
        )
        + "\n"
    )
    sys.stdout.write(str(f"CSV: {out}") + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
