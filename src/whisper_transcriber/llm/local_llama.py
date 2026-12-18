"""Local LLM with llama-cpp-python (T1.11, RF-09, rule 5.6-4, G3, G13).

- ``n_gpu_layers`` configurable (``-1`` = all) only if
  ``llama_cpp.llama_supports_gpu_offload()``; GPU load failure → reloads on CPU.
- ``n_ctx`` 4096 (legacy used 2048 and truncated long texts).
- Local ``model_path`` skips the Hub; offline without cached model → clear error.
- ``unload_after_s``: frees VRAM after an idle period.
"""

from __future__ import annotations

import gc
import importlib
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download

from whisper_transcriber.config import LlmLocal
from whisper_transcriber.llm.base import BackendName, BackendUnavailable, ChatMessage, LLMError
from whisper_transcriber.logging_setup import get_logger
from whisper_transcriber.model_revisions import GGUF_REVISIONS

log = get_logger("llm.local")

Downloader = Callable[..., str]


def _import_llama_cpp() -> Any:
    try:
        llama_cpp = importlib.import_module("llama_cpp")
    except ImportError as exc:
        raise BackendUnavailable(
            "llama-cpp-python is not installed: `uv sync --locked --extra llm` (see README "
            "for the CUDA/Metal wheel)"
        ) from exc
    return llama_cpp


class LocalLlama:
    name: BackendName = "local"
    is_cloud = False

    def __init__(  # noqa: PLR0913 (explicit DI hooks)
        self,
        cfg: LlmLocal,
        *,
        offline: bool = False,
        model_path: Path | None = None,
        llama_module: Any | None = None,
        downloader: Downloader | None = None,
        on_fallback: Callable[[str], None] | None = None,
        timer_factory: Callable[[float, Callable[[], None]], Any] | None = None,
    ) -> None:
        self.cfg = cfg
        self.offline = offline
        self._explicit_path = model_path
        self._llama_module = llama_module
        self._downloader = downloader
        self._on_fallback = on_fallback
        self._timer_factory = timer_factory or _daemon_timer
        self._model: Any | None = None
        self._lock = threading.RLock()
        self._gen_lock = threading.Lock()  # Llama generation is not thread-safe.
        self._busy = 0
        self._timer: Any | None = None
        self.gpu_layers: int | None = None
        self.fell_back = False
        self.last_used = 0.0

    def _llama(self) -> Any:
        if self._llama_module is None:
            self._llama_module = _import_llama_cpp()
        return self._llama_module

    def gpu_offload_supported(self) -> bool:
        try:
            return bool(self._llama().llama_supports_gpu_offload())
        except (AttributeError, ImportError, OSError, RuntimeError):
            return False

    def available(self) -> bool:
        if not self.cfg.enabled:
            return False
        try:
            self._llama()
        except BackendUnavailable:
            return False
        if self._explicit_path is not None:
            return self._explicit_path.is_file()
        return True  # Without an explicit path, the Hub resolves the cached model.

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def resolve_model_path(self) -> Path:
        if self._explicit_path is not None:
            if not self._explicit_path.is_file():
                raise BackendUnavailable(
                    f"llm.local.model_path does not exist: {self._explicit_path}"
                )
            return self._explicit_path
        download = self._downloader
        if download is None:
            download = hf_hub_download
        try:
            return Path(
                download(
                    repo_id=self.cfg.repo_id,
                    filename=self.cfg.filename,
                    local_files_only=self.offline,
                    revision=self.cfg.revision or GGUF_REVISIONS.get(self.cfg.repo_id),
                )
            )
        except Exception as exc:
            if self.offline:
                raise BackendUnavailable(
                    f"model {self.cfg.repo_id}/{self.cfg.filename} is not in cache and offline "
                    "mode is enabled; download it once online or set llm.local.model_path"
                ) from exc
            raise BackendUnavailable(f"could not download the LLM model: {exc}") from exc

    def load(self) -> None:
        with self._lock:
            if self._model is not None:
                return
            llama = self._llama()
            path = self.resolve_model_path()
            gpu_ok = self.gpu_offload_supported()
            layers = self.cfg.n_gpu_layers if gpu_ok else 0
            try:
                self._model = self._build(llama, path, layers)
                self.gpu_layers = layers
                self.fell_back = False
            except Exception as exc:
                if layers == 0:
                    raise LLMError(f"failed to load LLM: {exc}") from exc
                reason = f"{type(exc).__name__}: {exc}"
                log.warning("LLM on GPU failed (%s); reloading on CPU", reason)
                self._model = self._build(llama, path, 0)
                self.gpu_layers = 0
                self.fell_back = True
                if self._on_fallback is not None:
                    try:
                        self._on_fallback(reason)
                    except Exception:
                        log.exception("on_fallback failed")
            log.info(
                "LLM ready: %s (n_gpu_layers=%s, gpu_offload=%s, fell_back=%s)",
                path.name,
                self.gpu_layers,
                gpu_ok,
                self.fell_back,
            )

    def _build(self, llama: Any, path: Path, layers: int) -> Any:
        return llama.Llama(
            model_path=str(path),
            n_ctx=self.cfg.n_ctx,
            n_gpu_layers=layers,
            verbose=False,
        )

    def unload(self) -> None:
        with self._lock:
            if self._busy or self._model is None:
                return
            close = getattr(self._model, "close", None)
            if close is not None:
                try:
                    close()
                except Exception:
                    log.debug("llama close() failed", exc_info=True)
            self._model = None
            gc.collect()
            log.info("LLM unloaded after %s s idle", self.cfg.unload_after_s)

    def stream(
        self,
        messages: Sequence[ChatMessage],
        *,
        max_tokens: int,
        temperature: float,
        cancel: threading.Event,
    ) -> Iterator[str]:
        self._cancel_timer()
        # Llama contexts are not thread-safe. Serialize generation and allow waiters to cancel.
        while not self._gen_lock.acquire(timeout=0.05):
            if cancel.is_set():
                return
        try:
            if cancel.is_set():
                return
            with self._lock:
                self.load()
                model = self._model
                if model is None:
                    raise BackendUnavailable("local model failed to load")
                self._busy += 1
            try:
                chunks = model.create_chat_completion(
                    messages=[{"role": m.role, "content": m.content} for m in messages],
                    stream=True,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                for chunk in chunks:
                    if cancel.is_set():
                        break
                    delta = chunk["choices"][0].get("delta", {})
                    content = delta.get("content")
                    if content:
                        yield content
            finally:
                with self._lock:
                    self._busy -= 1
                self.last_used = time.monotonic()
                self._schedule_unload()
        finally:
            self._gen_lock.release()

    def _schedule_unload(self) -> None:
        if self.cfg.unload_after_s <= 0:
            return
        self._cancel_timer()
        self._timer = self._timer_factory(float(self.cfg.unload_after_s), self.unload)

    def _cancel_timer(self) -> None:
        timer, self._timer = self._timer, None
        if timer is not None:
            timer.cancel()


def _daemon_timer(seconds: float, fn: Callable[[], None]) -> threading.Timer:
    timer = threading.Timer(seconds, fn)
    timer.daemon = True
    timer.start()
    return timer
