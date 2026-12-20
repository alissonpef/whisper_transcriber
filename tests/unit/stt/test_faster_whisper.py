"""FasterWhisperSTT: contrato do transcribe, device auto, fallback CPU (T1.6)."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests.fakes import FakeSoundDevice, tone_words_audio, whisper_factory
from whisper_transcriber.audio.capture import SoundDeviceCapture
from whisper_transcriber.audio.endpointing import energy_endpointer
from whisper_transcriber.config import Config, SttSection
from whisper_transcriber.pipelines.dictation import (
    DictationHooks,
    DictationPipeline,
    build_initial_prompt,
)
from whisper_transcriber.stt.base import SttRequest
from whisper_transcriber.stt.faster_whisper_stt import (
    FasterWhisperSTT,
    ModelNotAvailable,
    find_cuda_dlls,
    prepare_cuda_dlls,
    resolve_compute_type,
    resolve_device,
)

AUDIO = np.zeros(16_000, dtype=np.float32)


def make_stt(cfg: SttSection | None = None, **kwargs: Any) -> FasterWhisperSTT:
    factory_kwargs = kwargs.pop("factory_kwargs", {})
    kwargs.setdefault("os_name", "linux")
    kwargs.setdefault("cuda_devices", lambda: 1)
    kwargs.setdefault("environ", {})
    return FasterWhisperSTT(
        cfg or SttSection(), model_factory=whisper_factory(**factory_kwargs), **kwargs
    )


def test_transcribe_kwargs_contract() -> None:
    stt = make_stt(SttSection(beam_size=3), factory_kwargs={"texts": ["", "roda o pytest"]})
    stt.load()
    req = SttRequest(hotwords="pytest, Kubernetes", initial_prompt="Estilo. contexto")
    out = stt.transcribe(AUDIO, req)

    model = stt._model
    kwargs = model.calls[-1]
    assert kwargs == {
        "language": "pt",
        "beam_size": 3,
        "vad_filter": True,
        "vad_parameters": {"min_silence_duration_ms": 500, "speech_pad_ms": 200},
        "condition_on_previous_text": False,
        "initial_prompt": "Estilo. contexto",
        "hotwords": "pytest, Kubernetes",
        "no_speech_threshold": 0.6,
    }
    assert "prefix" not in kwargs  # With prefix, faster-whisper ignores hotwords.
    assert out.text == out.raw_text == "roda o pytest"
    assert out.audio_secs == pytest.approx(1.0)
    assert out.no_speech is False
    assert out.avg_logprob == pytest.approx(-0.3)


def test_no_speech_when_empty_text() -> None:
    stt = make_stt(factory_kwargs={"texts": [""]})
    out = stt.transcribe(AUDIO, SttRequest())
    assert out.text == "" and out.no_speech


@pytest.mark.parametrize(
    ("os_name", "cuda", "requested", "expected"),
    [
        ("linux", 1, "auto", "cuda"),
        ("linux", 0, "auto", "cpu"),
        ("windows", 1, "auto", "cuda"),
        ("windows", 0, "auto", "cpu"),
        ("macos", 1, "auto", "cpu"),  # Apple Silicon: always CPU int8 (MPS = P2).
        ("macos", 0, "mps", "mps"),
        ("linux", 1, "cpu", "cpu"),
    ],
)
def test_auto_device_per_os(os_name: str, cuda: int, requested: str, expected: str) -> None:
    assert resolve_device(requested, os_name, lambda: cuda) == expected  # type: ignore[arg-type]
    stt = make_stt(SttSection(device=requested), os_name=os_name, cuda_devices=lambda: cuda)
    info = stt.load()
    assert info.device == expected
    assert info.compute_type == ("int8" if expected == "cpu" else "float16")
    assert stt._model.device == expected


def test_auto_device_when_driver_missing() -> None:
    def broken() -> int:
        raise RuntimeError("no CUDA driver")

    assert resolve_device("auto", "linux", broken) == "cpu"


def test_compute_type_auto_and_explicit() -> None:
    assert resolve_compute_type("auto", "cuda") == "float16"
    assert resolve_compute_type("auto", "cpu") == "int8"
    assert resolve_compute_type("int8_float16", "cuda") == "int8_float16"


@pytest.mark.parametrize("fail_at", ["init", "warmup"])
def test_cpu_fallback_on_cuda_error(fail_at: str) -> None:
    reasons: list[str] = []
    stt = make_stt(
        factory_kwargs={
            "fail_on": {"cuda": "Library cublas64_12.dll is not found or cannot be loaded"},
            "fail_at": fail_at,
            "texts": ["ok"],
        },
        on_fallback=reasons.append,
    )
    info = stt.load()
    assert (info.device, info.compute_type, info.fell_back) == ("cpu", "int8", True)
    assert len(reasons) == 1 and "cublas64_12" in reasons[0]
    assert stt.transcribe(AUDIO, SttRequest()).text == "ok"


def test_cpu_fallback_at_runtime() -> None:
    stt = make_stt(
        factory_kwargs={"fail_on": {"cuda": "CUDA error: out of memory"}, "fail_at": "runtime"},
    )
    assert stt.load().device == "cuda"
    out = stt.transcribe(AUDIO, SttRequest())  # 2nd GPU call fails -> falls back to CPU & retries.
    assert out.text == "text"
    assert stt.runtime.device == "cpu" and stt.runtime.fell_back


def test_no_fallback_when_disabled() -> None:
    stt = make_stt(
        SttSection(cpu_fallback=False),
        factory_kwargs={"fail_on": {"cuda": "cuda failure"}},
    )
    with pytest.raises(RuntimeError, match="cuda failure"):
        stt.load()


def test_non_cuda_runtime_error_is_not_masked() -> None:
    stt = make_stt(
        factory_kwargs={"fail_on": {"cuda": "tensor shape mismatch"}, "fail_at": "runtime"}
    )
    stt.load()
    with pytest.raises(RuntimeError, match="shape"):
        stt.transcribe(AUDIO, SttRequest())


def test_load_is_idempotent_and_prefers_local_cache() -> None:
    stt = make_stt()
    first = stt.load()
    assert stt.load() is first
    built = stt._model_factory.built  # type: ignore[union-attr]
    assert len(built) == 1 and built[0].local_files_only is True


def test_downloads_when_not_cached_online() -> None:
    stt = make_stt(factory_kwargs={"cached": False})
    stt.load()
    built = stt._model_factory.built  # type: ignore[union-attr]
    assert built[-1].local_files_only is False


def test_offline_missing_model_raises_clear_error() -> None:
    env: dict[str, str] = {}
    stt = make_stt(offline=True, environ=env, factory_kwargs={"cached": False})
    with pytest.raises(ModelNotAvailable, match="offline"):
        stt.load()
    assert env["HF_HUB_OFFLINE"] == "1"


def test_count_tokens_uses_hf_tokenizer() -> None:
    stt = make_stt()
    assert stt.count_tokens("pytest, Kubernetes, uv") == 5  # 3 words + 2 commas.


def test_prepare_cuda_dlls_adds_dir_and_path(tmp_path: Path) -> None:
    good = tmp_path / "cublas" / "bin"
    good.mkdir(parents=True)
    added: list[str] = []
    env = {"PATH": "C:\\Windows"}
    applied = prepare_cuda_dlls(
        [str(good), str(tmp_path / "does-not-exist")], environ=env, add_dll_directory=added.append
    )
    assert applied == added == [os.path.normpath(good)]
    assert env["PATH"].split(os.pathsep)[0] == os.path.normpath(good)
    prepare_cuda_dlls([str(good)], environ=env, add_dll_directory=added.append)
    assert env["PATH"].split(os.pathsep).count(os.path.normpath(good)) == 1


def test_find_cuda_dlls_reports_each_dll() -> None:
    def loader(name: str) -> object:
        if name == "cublasLt64_12.dll":
            raise OSError("not found")
        return object()

    assert find_cuda_dlls(loader) == {"cublas64_12.dll": True, "cublasLt64_12.dll": False}


def test_context_tail_passed_as_initial_prompt() -> None:
    """RF-07: the 2nd segment receives style + the last 30 words of the 1st as initial_prompt."""

    first = " ".join(f"word{i}" for i in range(40))
    cfg = Config()
    stt = make_stt(cfg.stt, factory_kwargs={"texts": ["", first, "second part"]})
    silence = np.zeros(16_000, dtype=np.float32)
    audio = np.concatenate(
        [tone_words_audio(["roda", "pytest"]), silence, tone_words_audio(["no", "container"])]
    )
    sd = FakeSoundDevice(audio, autoplay=True)
    pipeline = DictationPipeline(
        cfg,
        stt=stt,
        capture=SoundDeviceCapture(sd_module=sd),
        hooks=DictationHooks(endpointer_factory=energy_endpointer),
    )
    pipeline.start()
    deadline = time.monotonic() + 10
    while not sd.exhausted.is_set() and time.monotonic() < deadline:
        time.sleep(0.005)
    pipeline.stop(timeout_s=10)

    calls = stt._model.calls  # [aquecimento, 1º segmento, 2º segmento]
    assert calls[1]["initial_prompt"] == cfg.stt.style_prompt  # New session: style prompt only.
    expected_tail = " ".join(f"word{i}" for i in range(10, 40))
    assert calls[2]["initial_prompt"] == f"{cfg.stt.style_prompt} {expected_tail}"
    assert calls[2]["condition_on_previous_text"] is False
    assert "prefix" not in calls[2]
    assert build_initial_prompt("", "", 30) is None
    assert build_initial_prompt("Estilo.", "a b c", 2) == "Estilo. b c"
    assert build_initial_prompt("Estilo.", "a b c", 0) == "Estilo."
