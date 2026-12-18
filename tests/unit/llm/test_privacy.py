"""Offline mode (RF-12, RNF-12): no ``socket.connect`` calls to the network."""

from __future__ import annotations

import os
import socket
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests.fakes import FakeSoundDevice, whisper_factory
from whisper_transcriber.audio.capture import SoundDeviceCapture
from whisper_transcriber.bench.audio import FIXTURES_AUDIO, read_wav
from whisper_transcriber.config import Config, load_config
from whisper_transcriber.desktop import doctor
from whisper_transcriber.llm.base import BackendUnavailable
from whisper_transcriber.llm.local_llama import LocalLlama
from whisper_transcriber.pipelines.dictation import DictationPipeline
from whisper_transcriber.runtime import prepare_environment
from whisper_transcriber.stt.faster_whisper_stt import FasterWhisperSTT, ModelNotAvailable

CI_TINY = FIXTURES_AUDIO / "ci_tiny"
NETWORK_FAMILIES = {socket.AF_INET, socket.AF_INET6}


@pytest.fixture
def network_guard(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[Any]]:
    """Records and blocks any TCP/UDP connection (local IPC Unix socket is allowed)."""
    attempts: list[Any] = []
    original_connect = socket.socket.connect
    original_connect_ex = socket.socket.connect_ex

    def guarded(original: Any) -> Any:
        def connect(self: socket.socket, address: Any) -> Any:
            if self.family in NETWORK_FAMILIES:
                attempts.append(address)
                raise OSError("network blocked by privacy test")
            return original(self, address)

        return connect

    monkeypatch.setattr(socket.socket, "connect", guarded(original_connect))
    monkeypatch.setattr(socket.socket, "connect_ex", guarded(original_connect_ex))
    monkeypatch.delenv("HF_HUB_DISABLE_TELEMETRY", raising=False)
    yield attempts


def _assert_offline_dictation(cfg: Config) -> None:
    factory = whisper_factory(texts=["merge the branch"])
    stt = FasterWhisperSTT(cfg.stt, offline=True, model_factory=factory)
    audio = np.concatenate([np.zeros(4800, np.float32), read_wav(CI_TINY / "ci001.wav")])
    sd = FakeSoundDevice(audio, autoplay=True, realtime=False, pending_on_stop=2)
    pipeline = DictationPipeline(cfg, stt=stt, capture=SoundDeviceCapture(sd_module=sd))
    pipeline.prepare()
    pipeline.start()
    deadline = time.monotonic() + 10
    while not sd.exhausted.is_set() and time.monotonic() < deadline:
        time.sleep(0.01)
    result = pipeline.stop(timeout_s=10)
    assert result.text == "Merge the branch"
    assert factory.built[0].local_files_only is True


def test_offline_pipelines_open_no_sockets(network_guard: list[Any], tmp_path: Path) -> None:
    cfg = load_config()
    cfg.privacy.offline = True
    prepare_environment(cfg)
    assert os.environ["HF_HUB_OFFLINE"] == "1"

    empty_cache = tmp_path / "hf-empty"
    empty_cache.mkdir()
    cfg.stt.model = "tiny"
    cfg.stt.device = "cpu"
    stt = FasterWhisperSTT(cfg.stt, offline=True, download_root=str(empty_cache))
    with pytest.raises(ModelNotAvailable, match="offline"):
        stt.load()
    _assert_offline_dictation(cfg)

    # Simulate an empty cache so the test never depends on locally downloaded models.
    asked: list[bool] = []

    def empty_cache(**kwargs: Any) -> str:
        asked.append(kwargs["local_files_only"])
        raise FileNotFoundError("not in cache")

    llm = LocalLlama(cfg.llm.local, offline=True, llama_module=object(), downloader=empty_cache)
    with pytest.raises(BackendUnavailable, match="offline"):
        llm.resolve_model_path()
    assert asked == [True]

    # Doctor must also avoid the network.
    report = doctor.collect(cfg, doctor.DoctorOptions(cuda_devices=lambda: 0, probe_hotkey=False))
    assert report["config"]["offline"] is True

    assert network_guard == []


def test_network_guard_detects_connections(network_guard: list[Any]) -> None:
    """Self-check of the guard itself: a TCP connection is recorded and blocked."""
    with pytest.raises(OSError, match="blocked"):
        socket.create_connection(("127.0.0.1", 9), timeout=0.1)
    assert network_guard == [("127.0.0.1", 9)]
