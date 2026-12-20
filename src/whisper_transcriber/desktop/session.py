"""OS, graphical session, and environment detection (T1.10)."""

from __future__ import annotations

import ctypes
import os
import platform as _platform
import sys
from collections.abc import Callable, Mapping
from typing import cast

from whisper_transcriber.desktop.base import PlatformInfo, SessionType
from whisper_transcriber.paths import OSName, current_os


def linux_session(env: Mapping[str, str]) -> SessionType:
    kind = env.get("XDG_SESSION_TYPE", "").strip().lower()
    if kind in ("x11", "wayland"):
        return cast(SessionType, kind)
    if env.get("WAYLAND_DISPLAY"):
        return "wayland"
    if env.get("DISPLAY"):
        return "x11"
    return "unknown"


def windows_elevated() -> bool:
    """[W] current process elevated (``IsUserAnAdmin``)."""
    if sys.platform != "win32":
        return False
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except (AttributeError, OSError, RuntimeError):
        return False


def detect_platform(
    *,
    env: Mapping[str, str] | None = None,
    platform: str | None = None,
    machine: str | None = None,
    elevated: Callable[[], bool] | None = None,
) -> PlatformInfo:
    env = os.environ if env is None else env
    os_name: OSName = current_os(platform or sys.platform)
    arch = machine or _platform.machine()
    if os_name == "linux":
        return PlatformInfo(
            os="linux",
            arch=arch,
            session=linux_session(env),
            desktop=env.get("XDG_CURRENT_DESKTOP", ""),
            os_version=_platform.release(),
        )
    if os_name == "windows":
        check = elevated or windows_elevated
        return PlatformInfo(
            os="windows",
            arch=arch,
            session="windows",
            elevated=check(),
            os_version=_platform.version(),
        )
    return PlatformInfo(os="macos", arch=arch, session="quartz", os_version=_platform.mac_ver()[0])


def desktop_family(info: PlatformInfo) -> str:
    """``x11`` | ``wayland-gnome`` | ``wayland-wlroots`` | ``windows`` | ``macos`` | ``unknown``."""
    if info.os == "windows":
        return "windows"
    if info.os == "macos":
        return "macos"
    if info.session == "x11":
        return "x11"
    if info.session == "wayland":
        desktop = info.desktop.lower()
        if any(name in desktop for name in ("gnome", "kde", "plasma", "unity", "cinnamon")):
            return "wayland-gnome"
        return "wayland-wlroots"  # Hyprland, sway, river, wayfire...
    return "unknown"
