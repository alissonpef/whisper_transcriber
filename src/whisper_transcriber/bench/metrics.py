"""Measure accelerator and host memory and summarize benchmark samples."""

from __future__ import annotations

import importlib
import shutil
import subprocess
import sys
import threading
from collections.abc import Sequence

import numpy as np


def percentile(values: Sequence[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=float), q)) if values else float("nan")


class VramSampler:
    """Samples ``nvidia-smi`` at 10 Hz in a thread; peak minus idle value (MB)."""

    def __init__(self, interval_s: float = 0.1) -> None:
        self.interval_s = interval_s
        self.available = shutil.which("nvidia-smi") is not None
        self.idle_mb = self._read() if self.available else 0.0
        self.peak_mb = self.idle_mb
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @staticmethod
    def _read() -> float:
        nvidia_smi = shutil.which("nvidia-smi")
        if nvidia_smi is None:
            return 0.0
        try:
            out = subprocess.run(  # noqa: S603 (fixed nvidia-smi query, no shell)
                [nvidia_smi, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                check=False,
                timeout=5,
            ).stdout
            return float(out.strip().splitlines()[0])
        except (OSError, ValueError, IndexError, subprocess.SubprocessError):
            return 0.0

    def __enter__(self) -> VramSampler:
        if self.available:
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        return self

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            self.peak_mb = max(self.peak_mb, self._read())

    def __exit__(self, *_exc: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)

    @property
    def delta_mb(self) -> float:
        return max(0.0, self.peak_mb - self.idle_mb) if self.available else float("nan")


def rss_mb() -> float:
    try:
        importlib.import_module("psutil")
        psutil = sys.modules["psutil"]

        return float(psutil.Process().memory_info().rss) / 2**20
    except ImportError:
        return float("nan")
