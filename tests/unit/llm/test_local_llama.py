"""Local LLM: n_gpu_layers, CPU fallback, offline, and unloading (RF-09, rule 5.6-4)."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import pytest

from whisper_transcriber.config import LlmLocal
from whisper_transcriber.llm.base import BackendUnavailable, ChatMessage, LLMError
from whisper_transcriber.llm.local_llama import LocalLlama
from whisper_transcriber.llm.prompts import REWRITE_PROMPT, rewrite_messages


class FakeLlamaModule:
    def __init__(
        self, *, gpu: bool = True, fail_gpu: bool = False, tokens: list[str] | None = None
    ):
        self.gpu = gpu
        self.fail_gpu = fail_gpu
        self.tokens = tokens or ["Corrected ", "text."]
        self.built: list[dict[str, Any]] = []
        module = self

        class Llama:
            def __init__(self, **kwargs: Any) -> None:
                module.built.append(kwargs)
                if module.fail_gpu and kwargs["n_gpu_layers"] != 0:
                    raise RuntimeError("CUDA error: out of memory")
                self.closed = False

            def create_chat_completion(self, **kwargs: Any) -> Any:
                module.last_call = kwargs
                yield {"choices": [{"delta": {"role": "assistant"}}]}
                for token in module.tokens:
                    yield {"choices": [{"delta": {"content": token}}]}

            def close(self) -> None:
                self.closed = True

        self.Llama = Llama

    def llama_supports_gpu_offload(self) -> bool:
        return self.gpu


class FakeTimer:
    def __init__(self, seconds: float, fn: Any) -> None:
        self.seconds, self.fn, self.cancelled = seconds, fn, False

    def cancel(self) -> None:
        self.cancelled = True


def make(tmp_path: Path, module: FakeLlamaModule, **kwargs: Any) -> LocalLlama:
    model = tmp_path / "model.gguf"
    model.write_bytes(b"GGUF")
    cfg = kwargs.pop("cfg", LlmLocal())
    return LocalLlama(cfg, model_path=model, llama_module=module, **kwargs)


def collect(llm: LocalLlama, cancel: threading.Event | None = None) -> str:
    return "".join(
        llm.stream(
            rewrite_messages("text"),
            max_tokens=50,
            temperature=0.3,
            cancel=cancel or threading.Event(),
        )
    )


def test_n_gpu_layers_passed(tmp_path: Path) -> None:
    module = FakeLlamaModule(gpu=True)
    llm = make(tmp_path, module, cfg=LlmLocal(n_gpu_layers=-1))
    assert collect(llm) == "Corrected text."
    kwargs = module.built[0]
    assert kwargs["n_gpu_layers"] == -1
    assert kwargs["n_ctx"] == 4096
    assert kwargs["verbose"] is False
    assert kwargs["model_path"].endswith("model.gguf")
    assert llm.gpu_layers == -1 and not llm.fell_back
    assert module.last_call["stream"] is True and module.last_call["max_tokens"] == 50


def test_no_gpu_offload_uses_zero_layers(tmp_path: Path) -> None:
    module = FakeLlamaModule(gpu=False)
    llm = make(tmp_path, module)
    llm.load()
    assert module.built[0]["n_gpu_layers"] == 0


def test_gpu_failure_retries_on_cpu(tmp_path: Path) -> None:
    module = FakeLlamaModule(gpu=True, fail_gpu=True)
    reasons: list[str] = []
    llm = make(tmp_path, module, on_fallback=reasons.append)
    assert collect(llm) == "Corrected text."
    assert [b["n_gpu_layers"] for b in module.built] == [-1, 0]
    assert llm.fell_back and llm.gpu_layers == 0
    assert "out of memory" in reasons[0]


def test_cpu_load_failure_raises(tmp_path: Path) -> None:
    module = FakeLlamaModule(gpu=False)

    def broken(**_kwargs: Any) -> None:
        raise RuntimeError("corrupted file")

    module.Llama = broken  # type: ignore[assignment]
    with pytest.raises(LLMError, match="corrupted"):
        make(tmp_path, module).load()


def test_cancel_stops_stream(tmp_path: Path) -> None:
    module = FakeLlamaModule(tokens=["a", "b", "c"])
    llm = make(tmp_path, module)
    cancel = threading.Event()
    out = []
    for token in llm.stream(rewrite_messages("x"), max_tokens=5, temperature=0, cancel=cancel):
        out.append(token)
        cancel.set()
    assert out == ["a"]


def test_offline_without_cached_model(tmp_path: Path) -> None:
    def downloader(**kwargs: Any) -> str:
        assert kwargs["local_files_only"] is True
        raise FileNotFoundError("not cached")

    llm = LocalLlama(
        LlmLocal(), offline=True, llama_module=FakeLlamaModule(), downloader=downloader
    )
    with pytest.raises(BackendUnavailable, match="offline"):
        llm.load()


def test_hub_download_when_no_model_path() -> None:
    seen: dict[str, Any] = {}

    def downloader(**kwargs: Any) -> str:
        seen.update(kwargs)
        return "/cache/qwen.gguf"

    module = FakeLlamaModule()
    llm = LocalLlama(LlmLocal(), llama_module=module, downloader=downloader)
    llm.load()
    assert seen == {
        "repo_id": "unsloth/Qwen3.5-2B-GGUF",
        "filename": "Qwen3.5-2B-Q4_K_M.gguf",
        "local_files_only": False,
        "revision": "f6d5376be1edb4d416d56da11e5397a961aca8ae",
    }
    assert module.built[0]["model_path"].endswith("qwen.gguf")


def test_missing_model_path(tmp_path: Path) -> None:
    llm = LocalLlama(LlmLocal(), model_path=tmp_path / "x.gguf", llama_module=FakeLlamaModule())
    assert not llm.available()
    with pytest.raises(BackendUnavailable):
        llm.load()


def test_unload_after_idle(tmp_path: Path) -> None:
    timers: list[FakeTimer] = []

    def factory(seconds: float, fn: Any) -> FakeTimer:
        timers.append(FakeTimer(seconds, fn))
        return timers[-1]

    llm = make(tmp_path, FakeLlamaModule(), cfg=LlmLocal(unload_after_s=600), timer_factory=factory)
    collect(llm)
    assert llm.loaded and timers[-1].seconds == 600
    collect(llm)  # usar de novo cancela o timer anterior
    assert timers[0].cancelled
    timers[-1].fn()
    assert not llm.loaded
    assert collect(llm) == "Corrected text."  # recarrega sob demanda


def test_unload_disabled(tmp_path: Path) -> None:
    timers: list[Any] = []
    llm = make(
        tmp_path,
        FakeLlamaModule(),
        cfg=LlmLocal(unload_after_s=0),
        timer_factory=lambda s, f: timers.append(s),
    )
    collect(llm)
    assert timers == []


def test_rewrite_prompt_preserves_terms() -> None:
    assert "DO NOT alter technical terms" in REWRITE_PROMPT
    messages = rewrite_messages("run pytest")
    assert messages[0] == ChatMessage("system", REWRITE_PROMPT)
    assert messages[1].role == "user" and messages[1].content.endswith("run pytest")


class _BlockingModule(FakeLlamaModule):
    """The 1st generation blocks until ``release``; measures how many run concurrently."""

    def __init__(self) -> None:
        super().__init__()
        self.active = 0
        self.max_active = 0
        self.calls = 0
        self.release = threading.Event()
        self.entered = threading.Event()
        module = self
        base = self.Llama

        class Llama(base):  # type: ignore[valid-type, misc]
            def create_chat_completion(self, **kwargs: Any) -> Any:
                module.calls += 1
                module.active += 1
                module.max_active = max(module.max_active, module.active)
                module.entered.set()
                module.release.wait(5)
                try:
                    yield from super().create_chat_completion(**kwargs)
                finally:
                    module.active -= 1

        self.Llama = Llama


def _consume(llm: LocalLlama, cancel: threading.Event, out: list[str]) -> threading.Thread:
    def run() -> None:
        out.extend(
            llm.stream([ChatMessage("user", "hi")], max_tokens=10, temperature=0.1, cancel=cancel)
        )

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread


def test_generations_never_overlap_on_the_same_model(tmp_path: Path) -> None:
    """Regression: Llama is not thread-safe; Esc + new question/rewrite must not overlap."""
    module = _BlockingModule()
    llm = make(tmp_path, module)
    first_out: list[str] = []
    second_out: list[str] = []
    first_cancel = threading.Event()
    t1 = _consume(llm, first_cancel, first_out)
    assert module.entered.wait(5)
    first_cancel.set()  # User pressed Esc, but the 1st request is still evaluating the prompt.
    t2 = _consume(llm, threading.Event(), second_out)  # New question.
    t2.join(0.3)
    assert t2.is_alive() and module.calls == 1  # Waits for the 1st to finish; no parallel run.
    module.release.set()
    t1.join(5)
    t2.join(5)
    assert module.calls == 2 and module.max_active == 1
    assert second_out  # The 2nd request generated normally afterwards.


def test_waiting_generation_gives_up_when_cancelled(tmp_path: Path) -> None:
    module = _BlockingModule()
    llm = make(tmp_path, module)
    t1 = _consume(llm, threading.Event(), [])
    assert module.entered.wait(5)
    waiter_cancel = threading.Event()
    out: list[str] = []
    t2 = _consume(llm, waiter_cancel, out)
    t2.join(0.2)
    assert t2.is_alive()
    waiter_cancel.set()
    t2.join(2)
    assert not t2.is_alive() and out == [] and module.calls == 1  # Gave up without generating.
    module.release.set()
    t1.join(5)


def test_already_cancelled_stream_never_touches_the_model(tmp_path: Path) -> None:
    module = FakeLlamaModule()
    llm = make(tmp_path, module)
    cancel = threading.Event()
    cancel.set()
    out = list(
        llm.stream([ChatMessage("user", "oi")], max_tokens=10, temperature=0.1, cancel=cancel)
    )
    assert out == [] and not hasattr(module, "last_call")
