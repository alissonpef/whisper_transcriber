"""Testes de caracterização do código v1 (``4f9a3f2``): documentam G1, G2, G3, G16 e G17.

Todos DEVEM passar contra o legado; as correções da v2 têm testes próprios em ``tests/unit``.
"""

from __future__ import annotations

import importlib
import os
import queue
import signal
import sys
import threading
import time
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest

from tests.fakes import FakeSoundDevice

pytestmark = pytest.mark.legacy


def test_legacy_silence_flush_never_fires_during_continuous_stream(legacy: ModuleType) -> None:
    """G1: o "flush por silêncio" conta timeouts da fila, não silêncio acústico."""
    agent_mod = importlib.import_module("src.transcription_agent")
    audio_q: queue.Queue[Any] = queue.Queue()
    agent = agent_mod.TranscriptionAgent(
        audio_queue=audio_q,
        on_result=lambda _text: None,
        config=importlib.import_module("src.config").MODEL,
        model_override=object(),
    )
    finalized: list[int] = []
    agent._finalize_segment = lambda buf: finalized.append(len(buf))  # type: ignore[method-assign]
    loop = threading.Thread(target=agent._transcribe_loop, daemon=True)
    loop.start()

    # Stream contínuo de silêncio: 1 bloco de 4096 amostras (256 ms) a cada 256 ms por 5 s.
    silence = np.zeros((4096, 1), dtype=np.float32)
    deadline = time.perf_counter() + 5.0
    next_t = time.perf_counter()
    while time.perf_counter() < deadline:
        audio_q.put(silence)
        next_t += 0.256
        time.sleep(max(0.0, next_t - time.perf_counter()))

    agent._stop_event.set()
    loop.join(timeout=2.0)
    assert finalized == []


def test_legacy_stop_drains_pending_queue(
    legacy: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """G2: ``stop()`` desliga o flag antes do ``stream.stop()`` e descarta a fila."""
    audio_mod = importlib.import_module("src.audio_agent")
    fake_sd = FakeSoundDevice(np.ones(4096 * 4, np.float32), pending_on_stop=2)
    monkeypatch.setattr(audio_mod, "sd", fake_sd)
    audio_q: queue.Queue[Any] = queue.Queue(maxsize=100)
    agent = audio_mod.AudioAgent(audio_q, importlib.import_module("src.config").AUDIO)

    agent.start()
    for _ in range(10):
        audio_q.put(np.zeros((4096, 1), np.float32))
    agent.stop()

    stream = fake_sd.streams[0]
    assert stream.delivered_samples == 2 * 4096  # PortAudio entregou os pendentes no stop()...
    assert audio_q.empty()  # ...mas eles e os 10 blocos enfileirados foram descartados


def test_legacy_llama_has_no_gpu_layers(
    legacy: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """G3: ``Llama(...)`` é criado sem ``n_gpu_layers`` (default 0 = só CPU)."""
    captured: dict[str, Any] = {}

    class FakeLlama:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)

    monkeypatch.setitem(sys.modules, "llama_cpp", SimpleNamespace(Llama=FakeLlama))
    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(hf_hub_download=lambda **_kw: "/fake/model.gguf"),
    )
    llm_mod = importlib.import_module("src.llm_agent")
    llm_mod.LLMAgent()._ensure_model_loaded()

    assert captured["model_path"] == "/fake/model.gguf"
    assert captured["n_ctx"] == 2048
    assert "n_gpu_layers" not in captured


def test_legacy_pid_check_calls_os_kill_zero(
    legacy: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """G17: checar o PID usa ``os.kill(pid, 0)``; no Windows isso é ``TerminateProcess``."""
    lock_mod = importlib.import_module("src.utils.lockfile")
    calls: list[tuple[int, int]] = []
    monkeypatch.setattr(os, "kill", lambda pid, sig: calls.append((pid, sig)))

    assert lock_mod._pid_is_running(424242) is True
    assert calls == [(424242, 0)]


def test_legacy_second_instance_uses_sigusr1(
    legacy: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """G16: a rota de 2ª instância acessa ``signal.SIGUSR1`` direto (inexistente no Windows)."""
    monkeypatch.delattr(signal, "SIGUSR1", raising=False)

    class AlreadyRunningPopup:
        def __init__(self, **_kwargs: Any) -> None:
            raise RuntimeError("Popup already running")

    popup_stub = ModuleType("src.ui.popup_window")
    popup_stub.PopupWindow = AlreadyRunningPopup  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "src.ui.popup_window", popup_stub)
    lock_mod = importlib.import_module("src.utils.lockfile")
    monkeypatch.setattr(lock_mod, "get_pid", lambda: 4242)
    monkeypatch.setattr(os, "kill", lambda *_a: pytest.fail("não deveria chegar ao os.kill"))
    monkeypatch.setattr(sys, "argv", ["wt"])

    popup_main = importlib.import_module("src.transcriber_popup").main
    with pytest.raises(AttributeError, match="SIGUSR1"):
        popup_main()
