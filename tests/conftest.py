"""Shared fixtures: fakes (see ``tests/fakes.py``), directory isolation, and OS auto-skip."""

from __future__ import annotations

import os
import sys
import tempfile
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest

from tests.fakes import (
    FakeClipboard,
    FakeLLM,
    FakeQuartz,
    FakeRunner,
    FakeSoundDevice,
    FakeSTT,
    FakeTTS,
    FakeWin32,
)
from whisper_transcriber.paths import resolve_paths

_OS_MARKERS = {"linux": "linux", "windows": "win32", "macos": "darwin"}

# Cache real de modelos do Hugging Face, resolvido antes de qualquer teste mudar o HOME: os
# testes isolam config/dados do app, mas não devem baixar modelos de novo a cada execução
# (e o huggingface_hub congela o caminho do cache no 1º import).
_DEFAULT_HF_HOME = Path.home() / ".cache" / "huggingface"
_REAL_HF_HOME = Path(os.environ["HF_HOME"]) if "HF_HOME" in os.environ else _DEFAULT_HF_HOME
REAL_HF_HUB_CACHE = os.environ.get("HF_HUB_CACHE") or str(_REAL_HF_HOME / "hub")


def _real_voices_dir() -> Path:

    return resolve_paths().voices_dir


# Vozes do Piper do usuário, resolvidas antes do isolamento (só os testes @slow usam).
REAL_VOICES_DIR = _real_voices_dir()


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    for item in items:
        for marker, platform in _OS_MARKERS.items():
            # get_closest_marker (e não item.keywords, que inclui ids de parametrização).
            if item.get_closest_marker(marker) is not None and sys.platform != platform:
                item.add_marker(pytest.mark.skip(reason=f"runs only on {marker}"))


@pytest.fixture(autouse=True)
def isolated_app_dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Redirect app config/data/logs/runtime directories to a temporary directory."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(home / ".local" / "share"))
    monkeypatch.setenv("XDG_STATE_HOME", str(home / ".local" / "state"))
    local_appdata = home / "AppData" / "Local"
    monkeypatch.setenv("LOCALAPPDATA", str(local_appdata))
    monkeypatch.setenv("WIN_PD_OVERRIDE_LOCAL_APPDATA", str(local_appdata))
    for var in (
        "WHISPER_DEVICE",
        "WHISPER_MODEL",
        "WHISPER_COMPUTE_TYPE",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "HF_HUB_OFFLINE",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HF_HUB_CACHE", REAL_HF_HUB_CACHE)
    # [W] o named pipe é por usuário e global: um nome único por teste evita colidir com um
    # app real aberto (ou com outro teste).
    pipe_user = f"test-{uuid.uuid4().hex[:12]}"
    monkeypatch.setattr("whisper_transcriber.ipc._pipe_user", lambda: pipe_user)
    runtime: Path | None = None
    if sys.platform != "win32":
        # Caminho curto: sun_path tem ~104-108 bytes.
        runtime = Path(tempfile.gettempdir()) / f"wt-{uuid.uuid4().hex[:8]}"
        runtime.mkdir(mode=0o700)
        monkeypatch.setenv("XDG_RUNTIME_DIR", str(runtime))
    yield home
    if runtime is not None:
        for child in runtime.rglob("*"):
            if child.is_file() or child.is_socket():
                child.unlink(missing_ok=True)
        for child in sorted(runtime.rglob("*"), reverse=True):
            child.rmdir()
        runtime.rmdir()


@pytest.fixture
def fake_sd() -> FakeSoundDevice:
    return FakeSoundDevice()


@pytest.fixture
def fake_stt() -> FakeSTT:
    return FakeSTT(["test text"])


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def fake_tts() -> FakeTTS:
    return FakeTTS()


@pytest.fixture
def fake_clipboard() -> FakeClipboard:
    return FakeClipboard("previous")


@pytest.fixture
def fake_runner() -> FakeRunner:
    return FakeRunner()


@pytest.fixture
def fake_win32() -> FakeWin32:
    return FakeWin32()


@pytest.fixture
def fake_quartz() -> FakeQuartz:
    return FakeQuartz()
