"""Local TTS with Piper (T2.5, R12, R13).

``piper_tts`` (GPL-3.0-or-later) is an optional ``[tts]`` extra and is only imported here, inside
:meth:`PiperTTS.load`. The voice lives in ``{voices_dir}/<voice>.onnx`` (+ ``.onnx.json``) and
is downloaded via ``wt tts download`` (never mid-question: the app may be offline).
"""

from __future__ import annotations

import importlib
import sys
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np

from whisper_transcriber.config import TtsSection
from whisper_transcriber.logging_setup import get_logger, redacted_exception
from whisper_transcriber.tts.base import AudioChunk

log = get_logger(__name__)

DEFAULT_SAMPLE_RATE = 22_050  # vozes "medium" do Piper


class TtsUnavailable(RuntimeError):
    """Piper not installed or voice not downloaded."""


def _import_piper() -> Any:
    try:
        piper_tts = importlib.import_module("piper_tts")
    except ImportError as exc:
        raise TtsUnavailable(
            "Piper is not installed: run `uv sync --locked --extra tts` (GPL-3.0, see README)"
        ) from exc
    return piper_tts


def voice_files(voices_dir: Path, voice: str) -> tuple[Path, Path]:
    model = voices_dir / f"{voice}.onnx"
    return model, model.with_name(model.name + ".json")


def voice_installed(voices_dir: Path, voice: str) -> bool:
    return all(path.is_file() for path in voice_files(voices_dir, voice))


def download_command(voice: str, voices_dir: Path) -> list[str]:
    """``wt tts download``: Piper's own downloader (Hugging Face, identical on all 3 OSes)."""
    return [sys.executable, "-m", "piper_tts.download_voices", voice, "--data-dir", str(voices_dir)]


class PiperTTS:
    def __init__(
        self,
        cfg: TtsSection,
        voices_dir: Path,
        *,
        piper_loader: Callable[[], Any] = _import_piper,
    ) -> None:
        self.cfg = cfg
        self.voices_dir = Path(voices_dir)
        self._loader = piper_loader
        self._voice: Any = None
        self._syn_config: Any = None
        self._lock = threading.Lock()
        self.sample_rate = DEFAULT_SAMPLE_RATE
        self.used_cuda = False

    @property
    def loaded(self) -> bool:
        return self._voice is not None

    def available(self) -> bool:
        """Voice on disk; does not import Piper (cheap, for ``doctor``/UI)."""
        return voice_installed(self.voices_dir, self.cfg.voice)

    def load(self) -> None:
        with self._lock:
            if self._voice is not None:
                return
            model, config = voice_files(self.voices_dir, self.cfg.voice)
            if not (model.is_file() and config.is_file()):
                raise TtsUnavailable(
                    f"voice {self.cfg.voice} not found in {self.voices_dir}: "
                    f"run `wt tts download {self.cfg.voice}`"
                )
            piper = self._loader()
            voice = None
            if self.cfg.use_cuda:
                try:
                    voice = piper.PiperVoice.load(model, config_path=config, use_cuda=True)
                    self.used_cuda = True
                except (
                    Exception
                ) as exc:  # Keep Piper CUDA initialization failures inside this boundary.
                    log.warning(
                        "Piper cuda initialization failed (%s)",
                        type(exc).__name__,
                        exc_info=redacted_exception(exc),
                    )
            if voice is None:
                voice = piper.PiperVoice.load(model, config_path=config, use_cuda=False)
            self._syn_config = piper.SynthesisConfig(length_scale=self.cfg.length_scale)
            self.sample_rate = int(voice.config.sample_rate)
            self._voice = voice
            log.info("Piper: voice %s loaded (%d Hz)", self.cfg.voice, self.sample_rate)

    def synthesize(self, sentence: str) -> Iterator[AudioChunk]:
        if not sentence.strip():
            return
        if self._voice is None:
            self.load()
        for chunk in self._voice.synthesize(sentence, syn_config=self._syn_config):
            pcm = np.asarray(chunk.audio_int16_array, dtype=np.int16).reshape(-1)
            if pcm.size:
                yield AudioChunk(pcm=pcm, sample_rate=int(chunk.sample_rate))
