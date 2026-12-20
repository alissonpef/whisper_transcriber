"""Backend selection by OS/session and isolated imports (5.4.1, rule 5.6-10)."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import textwrap

import pytest

from tests.fakes import FakeRunner, FakeWin32
from whisper_transcriber.config import Config, DesktopLinux, DesktopSection, DesktopWindows
from whisper_transcriber.desktop.base import PlatformInfo
from whisper_transcriber.desktop.factory import select_backends
from whisper_transcriber.desktop.session import desktop_family, detect_platform, linux_session

ALL_TOOLS = {"xclip", "wl-copy", "wl-paste", "xdotool", "wtype", "ydotool", "notify-send"}


@pytest.mark.parametrize(
    ("info", "paste", "hotkeys", "clipboard"),
    [
        (PlatformInfo("linux", "x86_64", "x11", "GNOME"), "xdotool", "pynput", "LinuxClipboard"),
        (
            PlatformInfo("linux", "x86_64", "wayland", "GNOME"),
            "ydotool",
            "external",
            "LinuxClipboard",
        ),
        (
            PlatformInfo("linux", "x86_64", "wayland", "KDE"),
            "ydotool",
            "external",
            "LinuxClipboard",
        ),
        (
            PlatformInfo("linux", "x86_64", "wayland", "Hyprland"),
            "wtype",
            "external",
            "LinuxClipboard",
        ),
        (PlatformInfo("linux", "x86_64", "wayland", "sway"), "wtype", "external", "LinuxClipboard"),
        (
            PlatformInfo("windows", "AMD64", "windows"),
            "sendinput",
            "registerhotkey",
            "Win32Clipboard",
        ),
        # On hosts with Quartz installed (macOS), CGEvent is preferred over osascript.
        (PlatformInfo("macos", "arm64", "quartz"), "osascript", "pynput", "NSPasteboardClipboard"),
    ],
)
def test_selects_backends_per_platform(
    info: PlatformInfo, paste: str, hotkeys: str, clipboard: str, tmp_path
) -> None:
    sock = tmp_path / "ydotool.sock"
    sock.write_text("")
    runner = FakeRunner(available=set(ALL_TOOLS))
    backends = select_backends(
        Config(),
        info,
        runner=runner,
        which=runner.which,
        env={"YDOTOOL_SOCKET": str(sock)},
        win32={"user32": FakeWin32(), "kernel32": FakeWin32()},
    )
    expected_paste = (
        "cgevent"
        if info.os == "macos" and importlib.util.find_spec("Quartz") is not None
        else paste
    )
    assert backends.info == info
    assert backends.injector.method == expected_paste
    assert backends.hotkeys.name == hotkeys
    assert type(backends.clipboard).__name__ == clipboard
    assert backends.notes


def test_forced_backends_from_config() -> None:
    runner = FakeRunner(available=set(ALL_TOOLS))
    cfg = Config(
        desktop=DesktopSection(linux=DesktopLinux(injector="clipboard", hotkeys="external"))
    )
    backends = select_backends(
        cfg, PlatformInfo("linux", "x86_64", "x11"), runner=runner, which=runner.which
    )
    assert backends.injector.method == "clipboard_only"
    assert backends.hotkeys.name == "external"

    cfg = Config(
        desktop=DesktopSection(windows=DesktopWindows(injector="pynput", hotkeys="pynput"))
    )
    backends = select_backends(
        cfg, PlatformInfo("windows", "AMD64", "windows"), win32={"user32": FakeWin32()}
    )
    assert backends.hotkeys.name == "pynput"
    assert backends.injector.method in ("pynput", "clipboard_only")


def test_detect_platform_and_session() -> None:
    assert linux_session({"XDG_SESSION_TYPE": "wayland"}) == "wayland"
    assert linux_session({"WAYLAND_DISPLAY": "wayland-0"}) == "wayland"
    assert linux_session({"DISPLAY": ":0"}) == "x11"
    assert linux_session({}) == "unknown"
    info = detect_platform(
        env={"XDG_SESSION_TYPE": "x11", "XDG_CURRENT_DESKTOP": "KDE"},
        platform="linux",
        machine="x86_64",
    )
    assert (info.os, info.session, info.desktop, info.arch) == ("linux", "x11", "KDE", "x86_64")
    win = detect_platform(env={}, platform="win32", machine="AMD64", elevated=lambda: True)
    assert (win.os, win.session, win.elevated) == ("windows", "windows", True)
    assert detect_platform(env={}, platform="darwin").session == "quartz"
    assert desktop_family(PlatformInfo("linux", "x", "unknown")) == "unknown"


FOREIGN = {
    "linux": [
        "whisper_transcriber.desktop.windows",
        "whisper_transcriber.desktop.macos",
        "winreg",
        "AppKit",
        "Quartz",
    ],
    "windows": [
        "whisper_transcriber.desktop.linux",
        "whisper_transcriber.desktop.macos",
        "AppKit",
        "Quartz",
        "Xlib",
    ],
    "macos": [
        "whisper_transcriber.desktop.windows",
        "whisper_transcriber.desktop.linux",
        "winreg",
        "Xlib",
    ],
}


def test_no_foreign_imports() -> None:
    script = textwrap.dedent(
        """
        import json, sys
        import whisper_transcriber.cli
        from whisper_transcriber.config import Config
        from whisper_transcriber.desktop.factory import select_backends
        from whisper_transcriber.desktop.session import detect_platform
        info = detect_platform()
        select_backends(Config(), info)
        print(json.dumps({"os": info.os, "modules": sorted(sys.modules)}))
        """
    )
    out = subprocess.run(  # noqa: S603 (fixed sys.executable probe, no shell)
        [sys.executable, "-c", script], capture_output=True, text=True, check=True, timeout=60
    )
    data = json.loads(out.stdout.strip().splitlines()[-1])
    loaded = data["modules"]
    for prefix in FOREIGN[data["os"]]:
        assert not [m for m in loaded if m == prefix or m.startswith(prefix + ".")], prefix
    # Importing factory/cli must not load heavy libraries.
    for heavy in ("numpy", "ctranslate2", "faster_whisper", "llama_cpp", "tkinter", "pynput"):
        assert heavy not in loaded, heavy
