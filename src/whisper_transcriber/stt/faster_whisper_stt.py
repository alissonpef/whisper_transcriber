"""STT backend with faster-whisper (T1.6, rule 5.6-3, RF-07, RF-38, RF-39, RNF-18).

- ``device="auto"``: CUDA on Linux/Windows if a GPU is available and the model runs; CPU on macOS.
- ``compute_type="auto"``: ``float16`` on GPU, ``int8`` on CPU.
- Fallback to CPU int8 on load **and** at runtime. On Windows, missing cuBLAS only surfaces
  on the 1st inference (``Library cublas64_12.dll is not found``), so load runs a short warmup
  on the chosen device.
- [W] ``stt.cuda_dll_dirs``: ``os.add_dll_directory`` **and** prefix on ``PATH`` before
  importing CTranslate2. ``add_dll_directory`` alone is not enough: CTranslate2 loads cuBLAS
  with ``LoadLibrary`` without the flags that search those folders (verified, D-011).
- Offline: ``HF_HUB_OFFLINE=1`` + ``local_files_only=True``; missing model in cache → clear error.
- Never passes ``prefix`` (with ``prefix`` faster-whisper ignores ``hotwords``).
"""

from __future__ import annotations

import ctypes
import importlib
import os
import sys
import threading
import time
from collections.abc import Callable, Mapping, MutableMapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray
from tokenizers import Tokenizer

from whisper_transcriber.config import SttSection
from whisper_transcriber.logging_setup import get_logger, redacted_exception
from whisper_transcriber.model_revisions import WHISPER_REVISIONS
from whisper_transcriber.paths import OSName, current_os
from whisper_transcriber.stt.base import Device, RuntimeInfo, SttRequest, Transcript

log = get_logger("stt.faster_whisper")

SAMPLE_RATE = 16_000
NO_SPEECH_THRESHOLD = 0.6
VAD_PARAMETERS = {"min_silence_duration_ms": 500, "speech_pad_ms": 200}
CUDA_ERROR_MARKERS = ("cuda", "cublas", "cudnn", "libcuda", "cannot be loaded", "out of memory")
CUDA_DLLS = ("cublas64_12.dll", "cublasLt64_12.dll")
CUDA_INSTALL_HINT = (
    "install CUDA 12 cuBLAS (e.g. `uv pip install nvidia-cublas-cu12` and point "
    "stt.cuda_dll_dirs to its bin folder) or CUDA Toolkit 12: "
    "https://developer.nvidia.com/cuda-downloads"
)

ModelFactory = Callable[..., Any]


class ModelNotAvailable(RuntimeError):
    """Model missing from cache in offline mode (RF-12)."""


def resolve_device(requested: str, os_name: OSName, cuda_devices: Callable[[], int]) -> Device:
    """RF-38: ``auto`` → CUDA (L/W) if GPU is available; macOS always CPU."""
    if requested in ("cuda", "cpu", "mps"):
        return cast(Device, requested)
    if os_name == "macos":
        return "cpu"
    try:
        return "cuda" if cuda_devices() > 0 else "cpu"
    except Exception as exc:  # Keep CUDA probe failures inside this boundary.
        log.info("Cuda probe failed (%s)", type(exc).__name__, exc_info=redacted_exception(exc))
        return "cpu"


def resolve_compute_type(requested: str, device: Device) -> str:
    if requested != "auto":
        return cast(Device, requested)
    return "int8" if device == "cpu" else "float16"


def prepare_cuda_dlls(
    dirs: Sequence[str],
    *,
    environ: MutableMapping[str, str] | None = None,
    add_dll_directory: Callable[[str], Any] | None = None,
) -> list[str]:
    """[W] RF-39: makes cuBLAS discoverable before importing CTranslate2.

    Returns the applied folders (those that exist). Idempotent.
    """
    environ = os.environ if environ is None else environ
    if add_dll_directory is None:
        add_dll_directory = getattr(os, "add_dll_directory", None)
    applied: list[str] = []
    path_parts = environ.get("PATH", "").split(os.pathsep) if environ.get("PATH") else []
    for raw in dirs:
        folder = os.path.normpath(os.path.expandvars(str(Path(raw).expanduser())))
        if not Path(folder).is_dir():
            log.warning("stt.cuda_dll_dirs: nonexistent folder: %s", folder)
            continue
        if add_dll_directory is not None:
            add_dll_directory(folder)
        if folder not in path_parts:
            path_parts.insert(len(applied), folder)
        applied.append(folder)
    if applied:
        environ["PATH"] = os.pathsep.join(path_parts)
    return applied


def model_token_counter(
    model: str,
    *,
    download_root: str | None = None,
    revision: str = "",
) -> Callable[[str], int] | None:
    """Whisper token counter without loading CTranslate2 (``wt glossary check``).

    Uses the **cached** model's ``tokenizer.json`` (the same one ``WhisperModel`` loads);
    ``None`` if the model has not been downloaded yet. Never accesses the network.
    """
    try:
        download_model = importlib.import_module("faster_whisper.utils").download_model

        folder = Path(
            download_model(
                model,
                local_files_only=True,
                cache_dir=download_root,
                revision=revision or WHISPER_REVISIONS.get(model),
            )
        )
        tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    except Exception as exc:  # Keep tokenizer cache probe failures inside this boundary.
        log.debug(
            "Tokenizer cache probe failed (%s)",
            type(exc).__name__,
            exc_info=redacted_exception(exc),
        )
        return None
    return lambda text: len(tokenizer.encode(text, add_special_tokens=False).ids)


def find_cuda_dlls(loader: Callable[[str], Any] | None = None) -> dict[str, bool]:
    """[W] ``wt doctor``: do ``cublas64_12.dll``/``cublasLt64_12.dll`` load?"""
    if loader is None:
        if sys.platform != "win32":
            return dict.fromkeys(CUDA_DLLS, False)
        loader = ctypes.WinDLL
    result: dict[str, bool] = {}
    for name in CUDA_DLLS:
        try:
            loader(name)
            result[name] = True
        except OSError:
            result[name] = False
    return result


def _is_cuda_error(exc: BaseException) -> bool:
    message = str(exc).lower()
    return any(marker in message for marker in CUDA_ERROR_MARKERS)


def _default_cuda_count() -> int:
    ctranslate2 = importlib.import_module("ctranslate2")

    return int(ctranslate2.get_cuda_device_count())


class FasterWhisperSTT:
    """Implements :class:`~whisper_transcriber.stt.base.SpeechToText`."""

    def __init__(  # noqa: PLR0913 (explicit DI hooks)
        self,
        cfg: SttSection,
        *,
        language: str = "pt",
        os_name: OSName | None = None,
        offline: bool = False,
        download_root: str | None = None,
        model_factory: ModelFactory | None = None,
        cuda_devices: Callable[[], int] | None = None,
        environ: MutableMapping[str, str] | None = None,
        on_fallback: Callable[[str], None] | None = None,
        warmup: bool = True,
    ) -> None:
        self.cfg = cfg
        self.language = language
        self.os_name: OSName = os_name or current_os()
        self.offline = offline
        self.download_root = download_root
        self._model_factory = model_factory
        self._cuda_devices = cuda_devices or _default_cuda_count
        self._environ = os.environ if environ is None else environ
        self._on_fallback = on_fallback
        self._warmup = warmup
        self._model: Any | None = None
        self._runtime: RuntimeInfo | None = None
        self._lock = threading.RLock()

    @property
    def runtime(self) -> RuntimeInfo:
        if self._runtime is None:
            raise RuntimeError("model not loaded: call load()")
        return self._runtime

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> RuntimeInfo:
        with self._lock:
            if self._runtime is not None:
                return self._runtime
            self._prepare_environment()
            device = resolve_device(self.cfg.device, self.os_name, self._cuda_devices)
            compute = resolve_compute_type(self.cfg.compute_type, device)
            try:
                self._model = self._build(device, compute)
                if self._warmup:
                    self._warm(self._model)
                self._runtime = RuntimeInfo(self.cfg.model, device, compute)
            except ModelNotAvailable:
                raise
            except Exception as exc:
                if device == "cpu" or not self.cfg.cpu_fallback:
                    log.exception(
                        "failed to load Whisper (%s/%s): %s",
                        device,
                        compute,
                        type(exc).__name__,
                        exc_info=False,
                    )
                    raise
                self._fall_back(exc, during="load")
            log.info(
                "Whisper ready: model=%s device=%s compute=%s fell_back=%s",
                self.cfg.model,
                self.runtime.device,
                self.runtime.compute_type,
                self.runtime.fell_back,
            )
            return self.runtime

    def unload(self) -> None:
        with self._lock:
            self._model = None
            self._runtime = None

    def _prepare_environment(self) -> None:
        if self.offline:
            self._environ["HF_HUB_OFFLINE"] = "1"
        if self.os_name == "windows" and self.cfg.cuda_dll_dirs:
            prepare_cuda_dlls(self.cfg.cuda_dll_dirs, environ=self._environ)

    def _factory(self) -> ModelFactory:
        if self._model_factory is None:
            WhisperModel = importlib.import_module("faster_whisper").WhisperModel

            self._model_factory = WhisperModel
        return self._model_factory

    def _build(self, device: Device, compute: str) -> Any:
        factory = self._factory()
        kwargs: dict[str, Any] = {"device": device, "compute_type": compute}
        revision = self.cfg.revision or WHISPER_REVISIONS.get(self.cfg.model)
        if revision:
            kwargs["revision"] = revision
        if self.download_root:
            kwargs["download_root"] = self.download_root
        try:
            # Check the local cache before contacting the Hub.
            return factory(self.cfg.model, local_files_only=True, **kwargs)
        except Exception as exc:
            if not _looks_like_missing_model(exc):
                raise
            if self.offline:
                raise ModelNotAvailable(
                    f"model '{self.cfg.model}' is not in the local cache and offline mode is "
                    "enabled. Run `wt run` once without offline mode to download the model "
                    "(`wt doctor` shows what is in the cache)."
                ) from exc
        log.info("downloading Whisper model '%s' (1st run)", self.cfg.model)
        return factory(self.cfg.model, local_files_only=False, **kwargs)

    def _warm(self, model: Any) -> None:
        segments, _info = model.transcribe(
            np.zeros(SAMPLE_RATE // 2, dtype=np.float32),
            language=self.language,
            beam_size=1,
            vad_filter=False,
            condition_on_previous_text=False,
        )
        for _ in segments:
            pass

    def _fall_back(self, exc: BaseException, *, during: str) -> None:
        reason = f"{type(exc).__name__}: {exc}"
        hint = f" ({CUDA_INSTALL_HINT})" if self.os_name == "windows" else ""
        log.warning("CUDA failed on %s (%s); using CPU int8%s", during, reason, hint)
        model = self._build("cpu", "int8")
        self._model = model
        self._runtime = RuntimeInfo(self.cfg.model, "cpu", "int8", fell_back=True)
        if self._on_fallback is not None:
            try:
                self._on_fallback(reason)
            except Exception:  # A notification failure must not interrupt transcription.
                log.exception("on_fallback failed")

    def transcribe(self, audio: NDArray[np.float32], req: SttRequest) -> Transcript:
        if self._model is None:
            self.load()
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        started = time.perf_counter()
        try:
            texts, probs, logprobs = self._run(audio, req)
        except Exception as exc:
            runtime = self.runtime
            if runtime.device == "cpu" or not self.cfg.cpu_fallback or not _is_cuda_error(exc):
                raise
            with self._lock:
                if self.runtime.device != "cpu":
                    self._fall_back(exc, during="runtime")
            texts, probs, logprobs = self._run(audio, req)
        raw = " ".join(texts).strip()
        no_speech = not raw or (bool(probs) and all(p > NO_SPEECH_THRESHOLD for p in probs))
        return Transcript(
            text=raw,
            raw_text=raw,
            audio_secs=audio.size / SAMPLE_RATE,
            elapsed_ms=int((time.perf_counter() - started) * 1000),
            no_speech=no_speech,
            avg_logprob=float(np.mean(logprobs)) if logprobs else None,
        )

    def transcribe_kwargs(self, req: SttRequest) -> dict[str, Any]:
        """Rule 5.6-3 (no ``prefix``)."""
        return {
            "language": req.language or self.language,
            "beam_size": self.cfg.beam_size,
            "vad_filter": True,
            "vad_parameters": dict(VAD_PARAMETERS),
            "condition_on_previous_text": False,
            "initial_prompt": req.initial_prompt,
            "hotwords": req.hotwords,
            "no_speech_threshold": NO_SPEECH_THRESHOLD,
        }

    def _run(
        self, audio: NDArray[np.float32], req: SttRequest
    ) -> tuple[list[str], list[float], list[float]]:
        model = self._model
        if not (model is not None):
            raise RuntimeError("invalid runtime state: expected model is not None")
        segments, _info = model.transcribe(audio, **self.transcribe_kwargs(req))
        texts: list[str] = []
        probs: list[float] = []
        logprobs: list[float] = []
        for segment in segments:  # Generator: inference runs lazily during iteration.
            text = str(getattr(segment, "text", "")).strip()
            if text:
                texts.append(text)
            prob = getattr(segment, "no_speech_prob", None)
            if prob is not None:
                probs.append(float(prob))
            logprob = getattr(segment, "avg_logprob", None)
            if logprob is not None:
                logprobs.append(float(logprob))
        return texts, probs, logprobs

    def count_tokens(self, text: str) -> int:
        """Whisper tokens (``model.hf_tokenizer``, a ``tokenizers.Tokenizer``)."""
        if self._model is None:
            self.load()
        tokenizer = getattr(self._model, "hf_tokenizer", None)
        if tokenizer is None:  # Use a conservative estimate if no tokenizer is available.
            return max(1, int(len(text.split()) * 2.5))
        return len(tokenizer.encode(text, add_special_tokens=False).ids)


def _looks_like_missing_model(exc: BaseException) -> bool:
    name = type(exc).__name__
    if name in ("LocalEntryNotFoundError", "EntryNotFoundError", "RepositoryNotFoundError"):
        return True
    text = str(exc).lower()
    return any(
        marker in text
        for marker in ("local_files_only", "cannot find the requested files", "not found in cache")
    ) or isinstance(exc, FileNotFoundError)


def runtime_summary(runtime: RuntimeInfo) -> Mapping[str, Any]:
    return {
        "model": runtime.model,
        "device": runtime.device,
        "compute_type": runtime.compute_type,
        "fell_back": runtime.fell_back,
    }
