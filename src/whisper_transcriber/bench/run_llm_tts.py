"""Ask mode: LLM + TTS latency (A2.5/A2.6) and LLM quality (rule 6.4-4).

Two modes, using the app's **real** components (``AskPipeline``, ``LocalLlama``,
``PiperTTS``); only the microphone is fake (synthetic real-time WAV) and the speaker is null:

- ``--mode latency`` (default): spoken question (Piper -> WAV -> fake microphone) -> real STT ->
  LLM -> TTS. Measures TTFT (RNF-10), first audio from answer start (RNF-09), and
  question->speech = stop -> first audio (RNF-11), plus process VRAM (RNF-06).
- ``--mode quality``: the 20 questions from ``bench/ask_questions.py`` sent directly to the LLM,
  with automatic scoring by required words (proxy; see module) and tokens/s.

First audio is the timestamp when the first chunk leaves TTS (the output device buffer adds a
few ms that the bench does not measure; ``--play`` plays audio for real, to verify by ear).

Examples::

    uv run poe bench qa --device cuda --runs 40 \
        --cuda-dll-dir <cublas/bin> --cuda-dll-dir <cuda_runtime/bin>
    uv run poe bench qa --mode quality --repo-id Qwen/Qwen3-4B-GGUF \
        --filename Qwen3-4B-Q4_K_M.gguf
    uv run poe bench qa --backend gemini   # requires GEMINI_API_KEY (pending)
"""

from __future__ import annotations

import argparse
import importlib
import math
import sys
import threading
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from tests.fakes import FakeSoundDevice
from whisper_transcriber.audio.capture import SoundDeviceCapture
from whisper_transcriber.audio.playback import SoundDevicePlayer
from whisper_transcriber.bench.ask_questions import QUESTIONS, AskQuestion, score_answer
from whisper_transcriber.bench.audio import SAMPLE_RATE
from whisper_transcriber.bench.gen_synthetic import synthesize
from whisper_transcriber.bench.metrics import (
    VramSampler,
    percentile,
)
from whisper_transcriber.bench.results import (
    RESULTS_DIR,
    append_csv,
    run_metadata,
    safe_console,
)
from whisper_transcriber.config import EXAMPLE_GLOSSARY, Config, TtsSection
from whisper_transcriber.llm.base import ChatMessage
from whisper_transcriber.llm.gemini import build_gemini
from whisper_transcriber.llm.local_llama import LocalLlama
from whisper_transcriber.llm.router import LLMRouter
from whisper_transcriber.pipelines.ask import AskOptions, AskPipeline
from whisper_transcriber.pipelines.dictation import DictationPipeline
from whisper_transcriber.stt.faster_whisper_stt import FasterWhisperSTT, prepare_cuda_dlls
from whisper_transcriber.stt.glossary import load_glossary
from whisper_transcriber.tts.piper_tts import PiperTTS, voice_files, voice_installed

LEAD_S = 0.3
META = (
    "git_sha",
    "date",
    "os",
    "os_version",
    "arch",
    "accel",
    "hardware_id",
    "config_hash",
    "mode",
    "backend",
    "llm",
    "voice",
    "stt_model",
    "device",
)
LATENCY_FIELDS = (
    *META,
    "run",
    "question_id",
    "audio_s",
    "ttft_ms",
    "first_audio_ms",
    "q2s_ms",
    "answer_chars",
    "sentences",
    "dropped_blocks",
)
QUALITY_FIELDS = (
    *META,
    "question_id",
    "passed",
    "ttft_ms",
    "total_ms",
    "tokens_per_s",
    "answer_chars",
    "answer",
)
SUMMARY_FIELDS = (
    *META,
    "runs",
    "ttft_p50_ms",
    "ttft_p95_ms",
    "first_audio_p50_ms",
    "first_audio_p95_ms",
    "q2s_p50_ms",
    "q2s_p95_ms",
    "score",
    "questions",
    "tokens_per_s_p50",
    "vram_delta_mb",
)


class NullPlayer:
    """Consumes chunks without playing; ``realtime`` sleeps for the audio duration (like real)."""

    def __init__(self, *, realtime: bool = False) -> None:
        self.realtime = realtime

    def play(self, chunks: Any, cancel: threading.Event) -> None:
        for chunk in chunks:
            if cancel.is_set():
                return
            if self.realtime:
                time.sleep(len(chunk.pcm) / chunk.sample_rate)


class NoThinkLLM:
    """Qwen3: disables "thinking" mode (``/no_think``) and discards an empty ``<think>`` block."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.name = inner.name
        self.is_cloud = inner.is_cloud

    def __getattr__(self, item: str) -> Any:
        return getattr(self._inner, item)

    def available(self) -> bool:
        return bool(self._inner.available())

    def stream(self, messages: Sequence[Any], **kwargs: Any) -> Iterator[str]:

        patched = list(messages)
        last = patched[-1]
        patched[-1] = ChatMessage(last.role, f"{last.content} /no_think")
        buffer = ""
        in_think = False
        for delta in self._inner.stream(patched, **kwargs):
            buffer += delta
            if not in_think and buffer.lstrip().startswith("<think>"):
                in_think = True
            if in_think:
                if "</think>" not in buffer:
                    continue
                buffer = buffer.split("</think>", 1)[1].lstrip()
                in_think = False
                if not buffer:
                    continue
            elif len(buffer.lstrip()) < len("<think>") and "<think>".startswith(buffer.lstrip()):
                continue  # This may be the beginning of "<think>".
            yield buffer
            buffer = ""
        if buffer and not in_think:
            yield buffer


def build_llm(args: argparse.Namespace) -> tuple[Any, str]:

    cfg = Config()
    local = cfg.llm.local
    if args.repo_id:
        local.repo_id = args.repo_id
    if args.filename:
        local.filename = args.filename
    local.n_gpu_layers = -1 if args.device == "cuda" else 0
    local.unload_after_s = 0
    model_path = Path(args.model_path) if args.model_path else None
    llm = LocalLlama(local, offline=False, model_path=model_path)
    label = model_path.name if model_path else local.filename
    llm.load()
    if args.device == "cuda" and llm.gpu_layers == 0:
        raise SystemExit("LLM fell back to CPU: check llama-cpp-python with CUDA and the DLLs")
    wrapped: Any = NoThinkLLM(llm) if "qwen3" in label.lower() else llm
    return wrapped, label


def build_router(args: argparse.Namespace, llm: Any) -> Any:

    if args.backend == "gemini":
        cloud = build_gemini(Config())
        if cloud is None:
            sys.stdout.write(
                "Gemini unavailable: set GEMINI_API_KEY (and privacy.offline=false)." + "\n"
            )
            raise SystemExit(3)
        return LLMRouter(mode="gemini", local=None, cloud=cloud)
    return LLMRouter(mode="local", local=llm, cloud=None)


def build_tts(args: argparse.Namespace) -> Any:

    voices_dir = Config().voices_dir
    if not voice_installed(voices_dir, args.voice):
        sys.stdout.write(str(f"Missing voice: run `uv run wt tts download {args.voice}`") + "\n")
        raise SystemExit(3)
    tts = PiperTTS(TtsSection(voice=args.voice), voices_dir)
    tts.load()
    return tts


def make_ask(args: argparse.Namespace, router: Any, tts: Any, *, speak: bool) -> Any:

    cfg = Config()
    player: Any = SoundDevicePlayer() if args.play else NullPlayer(realtime=args.realtime_playback)
    return AskPipeline(
        router=router,
        tts=tts if speak else None,
        player=player if speak else None,
        options=AskOptions(
            use_clipboard="never",
            max_tokens=cfg.ask.max_tokens,
            temperature=cfg.llm.local.temperature,
            speak=speak,
        ),
    )


def run_quality(args: argparse.Namespace, meta: dict[str, Any], llm: Any, out: Path) -> int:
    ask = make_ask(args, build_router(args, llm), None, speak=False)
    rows: list[dict[str, Any]] = []
    passed = 0
    ask.answer(QUESTIONS[0].text, clipboard=None, cancel=threading.Event())  # aquecimento
    for question in QUESTIONS:
        result = ask.answer(question.text, clipboard=None, cancel=threading.Event())
        ok = score_answer(question, result.answer)
        passed += ok
        tokens = max(1, len(result.answer.split()) * 4 // 3)  # ~tokens (proxy: 1,33 por palavra)
        secs = max(1e-3, (result.total_ms - (result.first_token_ms or 0)) / 1000)
        rows.append(
            {
                **meta,
                "question_id": question.id,
                "passed": int(ok),
                "ttft_ms": result.first_token_ms,
                "total_ms": result.total_ms,
                "tokens_per_s": round(tokens / secs, 1),
                "answer_chars": len(result.answer),
                "answer": " ".join(result.answer.split()),
            }
        )
        sys.stdout.write(
            str(f"{question.id} {('OK ' if ok else 'ERR')} ttft={result.first_token_ms} ms") + "\n"
        )
    append_csv(out, rows, QUALITY_FIELDS)
    ttft = [float(r["ttft_ms"]) for r in rows if r["ttft_ms"] is not None]
    tps = [float(r["tokens_per_s"]) for r in rows]
    summary = {
        **meta,
        "runs": len(rows),
        "ttft_p50_ms": round(percentile(ttft, 50), 1),
        "ttft_p95_ms": round(percentile(ttft, 95), 1),
        "score": passed,
        "questions": len(rows),
        "tokens_per_s_p50": round(percentile(tps, 50), 1),
    }
    append_csv(out.with_name(out.stem + "_summary.csv"), [summary], SUMMARY_FIELDS)
    sys.stdout.write(
        str(
            f"{meta['llm']} [{meta['device']}] score {passed}/{len(rows)}"
            f" ttft p50={summary['ttft_p50_ms']}"
            f" p95={summary['ttft_p95_ms']} ms"
            f" ~{summary['tokens_per_s_p50']} tok/s"
        )
        + "\n"
    )
    sys.stdout.write(str(f"CSV: {out}") + "\n")
    return 0


def question_audio(voice: Any, text: str, cache: dict[str, Any]) -> Any:

    if text not in cache:
        cache[text] = synthesize(voice, text, 0.95)
    return cache[text]


def _latency_pipeline(args: argparse.Namespace) -> tuple[Config, DictationPipeline]:
    cfg = Config()
    cfg.stt.model = args.stt_model
    cfg.stt.device = args.device
    cfg.stt.compute_type = "float16" if args.device == "cuda" else "int8"
    cfg.stt.cpu_fallback = False
    cfg.stt.cuda_dll_dirs = list(args.cuda_dll_dir or [])
    pipeline = DictationPipeline(
        cfg,
        stt=FasterWhisperSTT(cfg.stt, os_name=cfg.os_name),
        capture=SoundDeviceCapture(),
        glossary=load_glossary(EXAMPLE_GLOSSARY),
    )
    pipeline.prepare()
    return cfg, pipeline


@dataclass(slots=True)
class LatencyRun:
    args: argparse.Namespace
    metadata: dict[str, Any]
    output: Path
    vram: VramSampler


def run_latency(run: LatencyRun, llm: Any, tts: Any) -> int:
    PiperVoice = importlib.import_module("piper_tts").PiperVoice
    args, meta, out, vram = run.args, run.metadata, run.output, run.vram
    cfg, pipeline = _latency_pipeline(args)
    ask = make_ask(args, build_router(args, llm), tts, speak=True)
    ask.prepare()

    model, config = voice_files(cfg.voices_dir, args.voice)
    voice = PiperVoice.load(model, config_path=config)
    cache: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []

    def one(question: AskQuestion, run: int) -> dict[str, Any]:
        audio = question_audio(voice, question.text, cache)
        stream = np.concatenate([np.zeros(int(LEAD_S * SAMPLE_RATE), np.float32), audio])
        sd = FakeSoundDevice(stream, autoplay=True, realtime=True, pending_on_stop=2)
        pipeline.capture = SoundDeviceCapture(sd_module=sd)
        pipeline.start()
        if not sd.exhausted.wait(timeout=stream.size / SAMPLE_RATE + 30):
            raise RuntimeError("fake microphone did not finish")
        t_stop = time.perf_counter()
        result = pipeline.stop(timeout_s=60)
        first: list[float] = []
        answer = ask.answer(
            result.text or question.text,
            clipboard=None,
            cancel=threading.Event(),
            on_first_audio=lambda: first.append(time.perf_counter()),
        )
        return {
            **meta,
            "run": run,
            "question_id": question.id,
            "audio_s": round(audio.size / SAMPLE_RATE, 2),
            "ttft_ms": answer.first_token_ms,
            "first_audio_ms": answer.first_audio_ms,
            "q2s_ms": round((first[0] - t_stop) * 1000, 1) if first else float("nan"),
            "answer_chars": len(answer.answer),
            "sentences": answer.answer.count(". ") + 1,
            "dropped_blocks": result.dropped_blocks,
        }

    one(QUESTIONS[0], 0)  # Warm up KV and CUDA graphs without recording the sample.
    for i in range(args.runs):
        question = QUESTIONS[i % len(QUESTIONS)]
        row = one(question, i + 1)
        rows.append(row)
        sys.stdout.write(
            str(
                f"[{i + 1:>3}/{args.runs}] {question.id}: ttft={row['ttft_ms']} ms "
                f"first_audio={row['first_audio_ms']} ms q2s={row['q2s_ms']} ms"
            )
            + "\n"
        )
    append_csv(out, rows, LATENCY_FIELDS)
    return summarize(rows, meta, out, vram.delta_mb)


def summarize(
    rows: list[dict[str, Any]], meta: dict[str, Any], out: Path, vram: float = float("nan")
) -> int:
    def col(name: str) -> list[float]:
        return [float(r[name]) for r in rows if r[name] is not None and r[name] == r[name]]

    summary = {
        **meta,
        "runs": len(rows),
        "ttft_p50_ms": round(percentile(col("ttft_ms"), 50), 1),
        "ttft_p95_ms": round(percentile(col("ttft_ms"), 95), 1),
        "first_audio_p50_ms": round(percentile(col("first_audio_ms"), 50), 1),
        "first_audio_p95_ms": round(percentile(col("first_audio_ms"), 95), 1),
        "q2s_p50_ms": round(percentile(col("q2s_ms"), 50), 1),
        "q2s_p95_ms": round(percentile(col("q2s_ms"), 95), 1),
        "vram_delta_mb": round(vram, 0) if not math.isnan(vram) else "",
    }
    append_csv(out.with_name(out.stem + "_summary.csv"), [summary], SUMMARY_FIELDS)
    sys.stdout.write(
        str(
            f"TTFT p50={summary['ttft_p50_ms']}"
            f" p95={summary['ttft_p95_ms']} ms (target <= 500) | "
            f"first_audio p50={summary['first_audio_p50_ms']} "
            f"p95={summary['first_audio_p95_ms']} ms (target <= 600) | "
            f"q2s p50={summary['q2s_p50_ms']} p95={summary['q2s_p95_ms']} ms "
            f"(target <= 2500) | VRAM delta={summary['vram_delta_mb']} MB"
        )
        + "\n"
    )
    sys.stdout.write(str(f"CSV: {out}") + "\n")
    return 0


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--mode", default="latency", choices=("latency", "quality"))
    parser.add_argument("--backend", default="local", choices=("local", "gemini"))
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--runs", type=int, default=40)
    parser.add_argument("--stt-model", default="small")
    parser.add_argument("--voice", default="pt_BR-faber-medium")
    parser.add_argument("--repo-id", default=None, help="HF repository for the GGUF")
    parser.add_argument("--filename", default=None, help="GGUF filename in the repository")
    parser.add_argument("--model-path", default=None, help="local GGUF (ignores repo/filename)")
    parser.add_argument("--cuda-dll-dir", action="append", help="[W] DLL folders (cuBLAS, llama)")
    parser.add_argument(
        "--llama-path", default=None, help="folder containing llama_cpp (PYTHONPATH)"
    )
    parser.add_argument("--play", action="store_true", help="play audio for real (manual)")
    parser.add_argument(
        "--realtime-playback", action="store_true", help="null player sleeps for audio duration"
    )
    parser.add_argument("--out", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    safe_console()

    if args.llama_path:
        sys.path.insert(0, args.llama_path)
    if args.cuda_dll_dir:
        prepare_cuda_dlls(args.cuda_dll_dir)

    with VramSampler() as vram:
        if args.backend == "local":
            llm, label = build_llm(args)
        else:
            llm, label = None, "gemini"
        tts = build_tts(args) if args.mode == "latency" else None
        config = {
            "mode": args.mode,
            "llm": label,
            "device": args.device,
            "voice": args.voice,
            "stt": args.stt_model,
        }
        meta = {
            **run_metadata(args.device, config),
            "mode": args.mode,
            "backend": args.backend,
            "llm": label,
            "voice": args.voice if tts else "",
            "stt_model": args.stt_model,
            "device": args.device,
        }
        out = (
            args.out or RESULTS_DIR / f"ask_{args.mode}_{time.strftime('%Y%m%d')}_{meta['os']}.csv"
        )
        if args.mode == "quality":
            return run_quality(args, meta, llm, out)
        return run_latency(LatencyRun(args, meta, out, vram), llm, tts)


if __name__ == "__main__":
    raise SystemExit(main())
