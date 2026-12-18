"""STT Matrix (Section 6.1): WER, CER, TermAcc, TailAcc, prompt leak, RTF, latency, VRAM, RAM.

Examples::

    uv run poe bench stt --dataset ci_tiny --models tiny --device cpu
    uv run poe bench stt --dataset own_voice --tail-check --models small \
        --glossary hotwords+aliases
"""

from __future__ import annotations

import argparse
import importlib
import sys
import time
from pathlib import Path
from typing import Any

from whisper_transcriber.bench.audio import (
    Clip,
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
    RESULTS_DIR,
    append_csv,
    run_metadata,
    safe_console,
)
from whisper_transcriber.bench.stt_engine import SttEngine
from whisper_transcriber.config import SttSection

GLOSSARY_MODES = ("none", "initial_prompt", "hotwords", "hotwords+aliases")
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
    "n_clips",
    "model",
    "device",
    "compute_type",
    "glossary_mode",
    "beam_size",
    "wer",
    "cer",
    "term_acc",
    "tail_acc",
    "prompt_leak_rate",
    "rtf_mean",
    "rtf_p95",
    "lat_p50_ms",
    "lat_p95_ms",
    "vram_peak_mb",
    "ram_peak_mb",
)
CLIP_FIELDS = ("model", "device", "compute_type", "glossary_mode", "id", "ref", "hyp", "ms")


def evaluate(engine: Any, clips: list[Clip]) -> tuple[dict[str, float], list[dict[str, Any]]]:
    jiwer = importlib.import_module("jiwer")

    refs, hyps, rtfs, lats, per_clip = [], [], [], [], []
    term_pairs, tails, leaks = [], [], []
    for clip in clips:
        audio = read_wav(clip.path)
        start = time.perf_counter()
        hyp = engine.transcribe(audio)
        elapsed = time.perf_counter() - start
        lats.append(elapsed * 1000)
        rtfs.append(elapsed / max(len(audio) / 16_000, 1e-6))
        per_clip.append({"id": clip.id, "ref": clip.text, "hyp": hyp, "ms": round(elapsed * 1000)})
        if not clip.text:
            leaks.append(bool(hyp.strip()))
            continue
        refs.append(normalize_text(clip.text))
        hyps.append(normalize_text(hyp))
        term_pairs.append((clip.terms, hyp))
        if clip.ends_with_term and clip.terms:
            tails.append(tail_hit(clip.terms[-1], hyp))
    metrics = {
        "n_clips": len(clips),
        "wer": jiwer.wer(refs, hyps) if refs else float("nan"),
        "cer": jiwer.cer(refs, hyps) if refs else float("nan"),
        "term_acc": term_accuracy(term_pairs),
        "tail_acc": sum(tails) / len(tails) if tails else float("nan"),
        "tail_hits": sum(tails),
        "tail_total": len(tails),
        "prompt_leak_rate": sum(leaks) / len(leaks) if leaks else float("nan"),
        "rtf_mean": sum(rtfs) / len(rtfs),
        "rtf_p95": percentile(rtfs, 95),
        "lat_p50_ms": percentile(lats, 50),
        "lat_p95_ms": percentile(lats, 95),
    }
    return metrics, per_clip


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        default="ci_tiny",
        choices=("ci_tiny", "synthetic", "own_voice", "fleurs_ptbr", "mls_pt"),
    )
    parser.add_argument("--models", nargs="+", default=["small"])
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda", "mps"))
    parser.add_argument("--compute-type", default=None, help="default: float16 (cuda) / int8 (cpu)")
    parser.add_argument(
        "--glossary", nargs="+", default=["hotwords+aliases"], choices=GLOSSARY_MODES
    )
    parser.add_argument(
        "--glossary-path", type=Path, default=None, help="default: hotwords.example.txt"
    )
    parser.add_argument("--language", help="override the selected corpus language")
    parser.add_argument("--beam-size", type=int, default=5)
    parser.add_argument("--tail-check", action="store_true", help="show tail clips that failed")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--per-clip", type=Path, default=None, help="CSV with hypothesis for each clip"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    safe_console()

    clips = load_manifest(args.dataset)
    language = args.language or corpus_language(args.dataset)
    compute_type = args.compute_type or ("float16" if args.device == "cuda" else "int8")
    out = args.out or RESULTS_DIR / f"stt_{time.strftime('%Y%m%d')}.csv"
    for model in args.models:
        for mode in args.glossary:
            config = {
                "model": model,
                "device": args.device,
                "compute_type": compute_type,
                "glossary_mode": mode,
                "beam_size": args.beam_size,
            }
            with VramSampler() as vram:
                settings = SttSection(
                    model=model,
                    device=args.device,
                    compute_type=compute_type,
                    beam_size=args.beam_size,
                    cpu_fallback=False,
                )
                engine = SttEngine(settings, mode, args.glossary_path, language=language)
                metrics, per_clip = evaluate(engine, clips)
            accel = engine.runtime.device
            row = {
                **run_metadata(accel, config),
                "dataset": args.dataset,
                **config,
                **metrics,
                "device": engine.runtime.device,
                "compute_type": engine.runtime.compute_type,
                "vram_peak_mb": vram.delta_mb,
                "ram_peak_mb": rss_mb(),
            }
            append_csv(out, [row], FIELDS)
            if args.per_clip:
                append_csv(args.per_clip, [{**config, **c} for c in per_clip], CLIP_FIELDS)
            sys.stdout.write(
                str(
                    f"{args.dataset} {model} {row['device']}/{row['compute_type']} {mode}:"
                    f" WER={metrics['wer']:.3f} CER={metrics['cer']:.3f}"
                    f" TermAcc={metrics['term_acc']:.3f}"
                    f" TailAcc={metrics['tail_hits']}/{metrics['tail_total']}"
                    f" leak={metrics['prompt_leak_rate']} RTF={metrics['rtf_mean']:.3f}"
                    f" p95={metrics['lat_p95_ms']:.0f}ms VRAM={vram.delta_mb:.0f}MB"
                )
                + "\n"
            )
            if args.tail_check:
                failed = [
                    c
                    for c, clip in zip(per_clip, clips, strict=True)
                    if clip.ends_with_term and clip.terms and not tail_hit(clip.terms[-1], c["hyp"])
                ]
                for c in failed:
                    sys.stdout.write(
                        str(f"  tail failed {c['id']}: {c['ref']!r} -> {c['hyp']!r}") + "\n"
                    )
    sys.stdout.write(str(f"CSV: {out}") + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
