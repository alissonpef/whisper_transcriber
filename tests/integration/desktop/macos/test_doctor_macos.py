"""[M] ``wt doctor`` with simulated Accessibility permission (RF-37)."""

from __future__ import annotations

from typing import Any

import pytest

from whisper_transcriber.config import load_config
from whisper_transcriber.desktop import doctor
from whisper_transcriber.desktop.base import PlatformInfo

pytestmark = pytest.mark.macos


class Sd:
    def query_devices(self, kind: str) -> dict[str, Any]:
        return {"name": "Mic", "hostapi": 0}

    def query_hostapis(self, index: int) -> dict[str, Any]:
        return {"name": "Core Audio"}

    class InputStream:
        def __init__(self, **_kw: Any) -> None: ...
        def start(self) -> None: ...
        def stop(self) -> None: ...
        def close(self) -> None: ...


def test_reports_missing_accessibility(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(doctor, "macos_accessibility", lambda: False)
    report = doctor.collect(
        load_config(),
        doctor.DoctorOptions(
            info=PlatformInfo("macos", "arm64", "quartz"),
            cuda_devices=lambda: 0,
            sd_module=Sd(),
            app_running=False,
            check_models=False,
        ),
    )
    assert report["macos"]["accessibility"] is False
    assert any("Accessibility" in problem for problem in report["problems"])
    assert report["stt"]["device"] == "cpu"
