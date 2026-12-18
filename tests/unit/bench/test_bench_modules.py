"""Unit tests for ``whisper_transcriber.bench`` helpers and scripts."""

from __future__ import annotations

import csv
import math
import sys
import threading
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from tests.fakes import FakeLLM
from whisper_transcriber.bench import audio as bench_audio
from whisper_transcriber.bench import (
    gen_synthetic,
    hardware,
    metrics,
    run_stt,
    stt_engine,
)
from whisper_transcriber.bench import run_e2e_latency as rel
from whisper_transcriber.bench import run_llm_tts as rlt
from whisper_transcriber.bench import run_trigger_latency as rtl
from whisper_transcriber.bench.ask_questions import QUESTIONS, score_answer
from whisper_transcriber.bench.run_llm_tts import NoThinkLLM, NullPlayer
from whisper_transcriber.config import SttSection
from whisper_transcriber.llm.base import ChatMessage
from whisper_transcriber.pipelines.dictation import DictationResult
from whisper_transcriber.stt.base import Transcript


def test_metrics_percentile_vram_and_rss(monkeypatch: pytest.MonkeyPatch) -> None:
    assert math.isnan(metrics.percentile([], 50))
    assert metrics.percentile([10.0, 20.0, 30.0], 50) == 20.0

    monkeypatch.setattr(metrics.shutil, "which", lambda _name: None)
    sampler = metrics.VramSampler(interval_s=0.01)
    assert sampler.available is False
    assert math.isnan(sampler.delta_mb)
    with sampler:
        pass

    monkeypatch.setattr(metrics.shutil, "which", lambda _name: "nvidia-smi")
    monkeypatch.setattr(
        metrics.subprocess,
        "run",
        lambda *_a, **_kw: SimpleNamespace(stdout="512\n"),
    )
    with metrics.VramSampler(interval_s=0.005) as active:
        active.peak_mb = 600.0
        assert active.delta_mb == 88.0

    monkeypatch.setitem(
        sys.modules,
        "psutil",
        SimpleNamespace(
            Process=lambda: SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=2**21))
        ),
    )
    assert metrics.rss_mb() == 2.0

    monkeypatch.setitem(sys.modules, "psutil", None)
    assert math.isnan(metrics.rss_mb())


def test_hardware_summary_and_probes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hardware, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(hardware.shutil, "which", lambda _name: None)
    assert hardware.gpu_lines() == ["- NVIDIA GPU: not found (nvidia-smi missing)"]

    monkeypatch.setattr(
        hardware.subprocess, "run", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("x"))
    )
    assert hardware._run(["echo"]) == ""

    monkeypatch.setattr(hardware.shutil, "which", lambda _name: "nvidia-smi")
    monkeypatch.setattr(
        hardware,
        "_run",
        lambda cmd: (
            "RTX 4070, 12288 MiB, 560.0"
            if any("--query-gpu" in part for part in cmd)
            else "| CUDA Version: 12.6 |"
        ),
    )
    gpu = hardware.gpu_lines()
    assert "- GPU: RTX 4070, 12288 MiB, 560.0" in gpu
    assert "- CUDA (driver): 12.6" in gpu

    monkeypatch.setitem(
        sys.modules,
        "psutil",
        SimpleNamespace(virtual_memory=lambda: SimpleNamespace(total=16 * 2**30)),
    )
    assert hardware.ram_gb() == "16.0 GB"
    monkeypatch.setitem(sys.modules, "psutil", None)
    assert hardware.ram_gb() == "n/a"

    assert hardware.main() == 0
    written = list(tmp_path.glob("HARDWARE_*.md"))
    assert len(written) == 1 and "# Hardware" in written[0].read_text(encoding="utf-8")


def test_bench_audio_helpers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert bench_audio.corpus_language("ci_tiny") == "en"
    assert bench_audio.corpus_language("fleurs_ptbr") == "pt"

    wav_path = tmp_path / "clip.wav"
    tone = np.sin(np.linspace(0, 2 * np.pi, 1600, dtype=np.float32)).astype(np.float32)
    bench_audio.write_wav(wav_path, tone, rate=8000)
    loaded = bench_audio.read_wav(wav_path)
    assert loaded.dtype == np.float32 and len(loaded) == 3200

    # Upsample, downsample, empty
    assert len(bench_audio.resample(np.array([], dtype=np.float32), 8000, 16000)) == 0
    assert len(bench_audio.resample(tone, 16000, 8000)) == 800

    # Stereo WAV is rejected
    stereo = tmp_path / "stereo.wav"
    with wave.open(str(stereo), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x00\x00\x00")
    with pytest.raises(ValueError, match="PCM16 mono"):
        bench_audio.read_wav(stereo)

    # Missing manifest exits
    monkeypatch.setattr(bench_audio, "PUBLIC_DIR", tmp_path / "missing")
    with pytest.raises(SystemExit, match="Manifest not found"):
        bench_audio.load_manifest("fleurs_ptbr")


def test_gen_synthetic_helpers_and_main(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert gen_synthetic.default_voice_path("v").name == "v.onnx"
    silent = np.zeros(100, dtype=np.float32)
    assert len(gen_synthetic.trim_silence(silent)) == 100
    padded = np.zeros(8000, dtype=np.float32)
    padded[4000:4100] = 0.5
    assert len(gen_synthetic.trim_silence(padded)) < 8000

    clips = gen_synthetic.silence_clips(np.random.default_rng(1))
    assert len(clips) == 2

    class FakePiperVoice:
        def __init__(self) -> None:
            self.config = SimpleNamespace(sample_rate=16000)

        @staticmethod
        def load(_path: Path) -> FakePiperVoice:
            return FakePiperVoice()

        def synthesize(self, _text: str, /, **_kw: object) -> list[Any]:
            return [SimpleNamespace(audio_int16_array=np.ones(800, dtype=np.int16))]

    monkeypatch.setitem(
        sys.modules,
        "piper_tts",
        SimpleNamespace(PiperVoice=FakePiperVoice, SynthesisConfig=lambda **kw: kw),
    )

    assert gen_synthetic.main(["--voice-path", str(tmp_path / "no.onnx")]) == 3

    voice_file = tmp_path / "voice.onnx"
    voice_file.write_bytes(b"x")
    out_dir = tmp_path / "out"
    assert gen_synthetic.main(["--voice-path", str(voice_file), "--out", str(out_dir)]) == 0
    with (out_dir / "manifest.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter=";"))
    assert len(rows) == 7


def test_stt_engine_modes(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeStt:
        def __init__(self, _cfg: SttSection) -> None:
            self.runtime = SimpleNamespace(model="small", device="cpu", compute_type="int8")

        def load(self) -> None:
            pass

        def count_tokens(self, text: str) -> int:
            return len(text.split())

        def transcribe(self, _audio: Any, _req: Any) -> Any:
            return Transcript(
                text="hello whisper",
                raw_text="hello whisper",
                audio_secs=0.1,
                elapsed_ms=1.0,
                no_speech=False,
            )

    monkeypatch.setattr(stt_engine, "FasterWhisperSTT", FakeStt)
    audio = np.zeros(1600, dtype=np.float32)

    for mode in stt_engine.GLOSSARY_MODES:
        eng = stt_engine.SttEngine(SttSection(), mode, None, language="pt")
        assert eng.runtime.model == "small"
        assert isinstance(eng.transcribe(audio), str)

    with pytest.raises(ValueError, match="invalid glossary_mode"):
        stt_engine.SttEngine(SttSection(), "bad", None, language="en")


def test_run_stt_evaluate_and_main(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clip1 = tmp_path / "a.wav"
    clip2 = tmp_path / "silence.wav"
    tone = np.zeros(1600, dtype=np.float32)
    bench_audio.write_wav(clip1, tone)
    bench_audio.write_wav(clip2, tone)
    clips = [
        bench_audio.Clip(
            id="a",
            path=clip1,
            text="use docker",
            terms=("docker",),
            ends_with_term=True,
            split="ci_tiny",
        ),
        bench_audio.Clip(
            id="silence",
            path=clip2,
            text="",
            terms=(),
            ends_with_term=False,
            split="ci_tiny",
        ),
    ]

    monkeypatch.setitem(
        sys.modules,
        "jiwer",
        SimpleNamespace(wer=lambda _r, _h: 0.25, cer=lambda _r, _h: 0.1),
    )

    class FakeEngine:
        runtime = SimpleNamespace(device="cpu", compute_type="int8")

        def transcribe(self, _audio: Any) -> str:
            return "use podman"

    monkeypatch.setattr(run_stt, "load_manifest", lambda _d: clips)
    monkeypatch.setattr(run_stt, "SttEngine", lambda *_a, **_kw: FakeEngine())
    out_csv = tmp_path / "stt.csv"
    per_clip_csv = tmp_path / "clips.csv"

    rc = run_stt.main(
        [
            "--dataset",
            "ci_tiny",
            "--models",
            "tiny",
            "--glossary",
            "none",
            "--tail-check",
            "--out",
            str(out_csv),
            "--per-clip",
            str(per_clip_csv),
        ]
    )
    assert rc == 0
    assert out_csv.is_file() and per_clip_csv.is_file()


def test_run_trigger_latency_main_and_measure_hotkey(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    samples = rtl.measure_hotkey(2)
    assert len(samples) == 2

    monkeypatch.setattr(rtl, "measure_trigger", lambda n: ([12.0] * n, "bench"))
    out_csv = tmp_path / "trigger.csv"
    assert rtl.main(["--runs", "2", "--ci", "--out", str(out_csv)]) == 0
    assert out_csv.is_file()


def test_ask_questions_scoring() -> None:
    assert len(QUESTIONS) >= 1
    first = QUESTIONS[0]
    assert score_answer(first, " ".join(g[0] for g in first.must)) is True
    assert score_answer(first, "unrelated answer") is False


def test_run_e2e_latency_build_run_and_main(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    timed = rel.TimedPaste()
    assert timed.available() is True
    timed.send("ctrl+v")
    assert timed.sent_at is not None

    real_timed = rel.TimedRealPaste(timed)
    assert real_timed.available() is True
    real_timed.send("ctrl+v")
    assert real_timed.name == "none"

    clip_path = tmp_path / "speech.wav"
    bench_audio.write_wav(clip_path, np.ones(1600, dtype=np.float32) * 0.1)
    clip = bench_audio.Clip(
        id="c1",
        path=clip_path,
        text="hello",
        terms=(),
        ends_with_term=False,
        split="ci_tiny",
    )

    class FakeStt:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            self.runtime = SimpleNamespace(device="cpu", compute_type="int8")

    class FakePipeline:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            self.stt = FakeStt()
            self.capture: Any = None

        def prepare(self) -> None:
            pass

        def start(self) -> None:
            self.capture.start(lambda _b: None)

        def stop(self, **_kw: Any) -> DictationResult:
            self.capture.stop(0)
            return DictationResult(
                session_id="s1",
                text="hello",
                raw_text="hello",
                segments=1,
                segments_transcribed=1,
                dropped=False,
                audio_secs=0.1,
                samples_captured=1600,
                samples_segmented=1600,
                finalize_ms=1.0,
                stt_ms=2.0,
                dropped_blocks=0,
            )

    monkeypatch.setattr(rel, "FasterWhisperSTT", FakeStt)
    monkeypatch.setattr(rel, "DictationPipeline", FakePipeline)
    monkeypatch.setattr(rel, "load_manifest", lambda _d: [clip])
    out_csv = tmp_path / "e2e.csv"
    assert (
        rel.main(["--dataset", "ci_tiny", "--device", "cpu", "--runs", "1", "--out", str(out_csv)])
        == 0
    )
    assert out_csv.is_file()
    assert out_csv.with_name(out_csv.stem + "_summary.csv").is_file()


def test_run_llm_tts_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    player = NullPlayer(realtime=False)
    cancel = threading.Event()
    player.play([SimpleNamespace(pcm=np.zeros(100), sample_rate=16000)], cancel)
    cancel.set()
    player.play([SimpleNamespace(pcm=np.zeros(100), sample_rate=16000)], cancel)

    llm = FakeLLM(tokens=["<think>abc</think>", "Final ", "answer."])
    wrapped = NoThinkLLM(llm)
    assert wrapped.available() is True
    out = "".join(
        wrapped.stream(
            [ChatMessage("user", "Hi")],
            max_tokens=50,
            temperature=0.1,
            cancel=threading.Event(),
        )
    )
    assert out == "Final answer."
    assert llm.calls[-1][-1].content.endswith("/no_think")


def test_run_llm_tts_quality_and_summarize(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    llm = FakeLLM(tokens=["contêiner ", "para ", "aplicação."])
    monkeypatch.setattr(rlt, "build_llm", lambda _args: (llm, "fake-llm"))
    out_csv = tmp_path / "qa_quality.csv"
    rc = rlt.main(["--mode", "quality", "--device", "cpu", "--out", str(out_csv)])
    assert rc == 0
    assert out_csv.is_file() and out_csv.with_name(out_csv.stem + "_summary.csv").is_file()

    lat_csv = tmp_path / "qa_latency.csv"
    assert (
        rlt.summarize(
            [{"ttft_ms": 100.0, "first_audio_ms": 200.0, "q2s_ms": 500.0}],
            {"llm": "fake-llm", "device": "cpu"},
            lat_csv,
            vram=128.0,
        )
        == 0
    )
    assert lat_csv.with_name(lat_csv.stem + "_summary.csv").is_file()
