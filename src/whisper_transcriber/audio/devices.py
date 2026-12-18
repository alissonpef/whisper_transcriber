"""Microphone list for the UI (deduplicated names across host APIs)."""

from __future__ import annotations

from typing import Any

from whisper_transcriber.audio.capture import _import_sounddevice


def list_input_devices(sd: Any | None = None) -> list[str]:
    """Available audio input names; empty if PortAudio/devices are unavailable."""
    try:
        if sd is None:
            sd = _import_sounddevice()
        devices = sd.query_devices()
    except (
        ImportError,
        OSError,
        RuntimeError,
        ValueError,
    ):  # Without PortAudio or a working driver, offer the system default only.
        return []
    names: list[str] = []
    for info in devices:
        if info.get("max_input_channels", 0) < 1:
            continue
        name = str(info.get("name", "")).strip()
        if name and name not in names:
            names.append(name)
    return names
