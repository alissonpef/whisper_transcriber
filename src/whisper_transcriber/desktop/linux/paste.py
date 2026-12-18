"""[L] Paste keystroke: ``xdotool`` (X11), ``wtype`` (wlroots/Hyprland), ``ydotool`` (GNOME/KDE).

``ydotool`` only counts as available when the ``ydotoold`` socket is present (opt-in:
requires ``/dev/uinput``). On X11 terminals the combo becomes ``terminal_paste_combo``.
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from whisper_transcriber.desktop.base import PasteError
from whisper_transcriber.desktop.hotkey_spec import MODIFIER_ORDER, parse_hotkey
from whisper_transcriber.desktop.linux._run import Runner, Which, default_runner, default_which

# códigos de tecla do Linux (input-event-codes.h) usados pelo ydotool
_EVDEV = {
    "ctrl": 29,
    "shift": 42,
    "alt": 56,
    "cmd": 125,
    "v": 47,
    "insert": 110,
    "enter": 28,
    "space": 57,
}


class _CommandPaste:
    name = "none"
    binary = ""

    def __init__(self, *, runner: Runner | None = None, which: Which | None = None) -> None:
        self._run = runner or default_runner
        self._which = which or default_which

    def available(self) -> bool:
        return self._which(self.binary) is not None

    def command(self, combo: str) -> list[str]:
        raise NotImplementedError

    def send(self, combo: str) -> None:
        cmd = self.command(combo)
        try:
            result = self._run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except (OSError, subprocess.SubprocessError) as exc:
            raise PasteError(f"{self.name}_failed", type(exc).__name__) from exc
        if result.returncode != 0:
            raise PasteError(f"{self.name}_failed", f"rc={result.returncode}")


class XdotoolPaste(_CommandPaste):
    name = "xdotool"
    binary = "xdotool"

    def command(self, combo: str) -> list[str]:
        return ["xdotool", "key", "--clearmodifiers", combo]


class WtypePaste(_CommandPaste):
    name = "wtype"
    binary = "wtype"

    def command(self, combo: str) -> list[str]:
        spec = parse_hotkey(combo)
        mods = [m for m in MODIFIER_ORDER if m in spec.modifiers]
        names = {"cmd": "logo"}
        key = {"insert": "Insert", "enter": "Return", "space": "space"}.get(spec.key, spec.key)
        cmd = ["wtype"]
        for mod in mods:
            cmd += ["-M", names.get(mod, mod)]
        cmd += ["-k", key] if len(key) > 1 else [key]
        for mod in reversed(mods):
            cmd += ["-m", names.get(mod, mod)]
        return cmd


class YdotoolPaste(_CommandPaste):
    name = "ydotool"
    binary = "ydotool"

    def __init__(
        self,
        *,
        runner: Runner | None = None,
        which: Which | None = None,
        env: Mapping[str, str] | None = None,
        exists: Callable[[str], bool] | None = None,
    ) -> None:
        super().__init__(runner=runner, which=which)
        self._env = os.environ if env is None else env
        self._exists = exists or (lambda p: Path(p).exists())

    def socket_candidates(self) -> list[str]:
        candidates = []
        if self._env.get("YDOTOOL_SOCKET"):
            candidates.append(self._env["YDOTOOL_SOCKET"])
        runtime = self._env.get("XDG_RUNTIME_DIR")
        if runtime:
            candidates.append(f"{runtime}/.ydotool_socket")
        # ydotoold's documented legacy socket location, not a file created by this app.
        candidates.append(str(Path(os.sep).resolve() / "tmp" / ".ydotool_socket"))
        return candidates

    def socket(self) -> str | None:
        return next((p for p in self.socket_candidates() if self._exists(p)), None)

    def available(self) -> bool:
        return super().available() and self.socket() is not None

    def command(self, combo: str) -> list[str]:
        spec = parse_hotkey(combo)
        mods = [_EVDEV[m] for m in MODIFIER_ORDER if m in spec.modifiers]
        key = _EVDEV.get(spec.key)
        if key is None:
            raise PasteError("ydotool_failed", f"key has no evdev code: {spec.key}")
        events = [f"{m}:1" for m in mods] + [f"{key}:1", f"{key}:0"]
        events += [f"{m}:0" for m in reversed(mods)]
        return ["ydotool", "key", *events]


def x11_active_window_class(runner: Runner | None = None) -> str:
    run = runner or default_runner
    try:
        result = run(["xdotool", "getactivewindow", "getwindowclassname"], capture_output=True)
    except (OSError, subprocess.SubprocessError):
        return ""
    return (result.stdout or "").strip() if result.returncode == 0 else ""


def terminal_combo_resolver(
    default_combo: str,
    terminal_combo: str,
    terminal_classes: Sequence[str],
    *,
    runner: Runner | None = None,
) -> Callable[[], str]:
    """[L X11] Ctrl+Shift+V when the active window is a known terminal."""
    classes = [c.lower() for c in terminal_classes]

    def resolve() -> str:
        window_class = x11_active_window_class(runner).lower()
        if window_class and any(c in window_class for c in classes):
            return terminal_combo
        return default_combo

    return resolve
