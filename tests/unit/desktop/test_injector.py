"""Injector: paste backend selection, fallback, clipboard restoration (RF-05/06/35)."""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from typing import Any

import pytest

from tests.fakes import FakeClipboard, FakeRunner
from whisper_transcriber.config import Config, OutputSection
from whisper_transcriber.desktop.base import InjectResult, PasteError, PlatformInfo
from whisper_transcriber.desktop.factory import select_backends
from whisper_transcriber.desktop.injector import Injector, InjectorOptions

X11 = PlatformInfo(os="linux", arch="x86_64", session="x11", desktop="GNOME")
GNOME_WAYLAND = PlatformInfo(os="linux", arch="x86_64", session="wayland", desktop="ubuntu:GNOME")
HYPRLAND = PlatformInfo(os="linux", arch="x86_64", session="wayland", desktop="Hyprland")


class ClipboardRunner(FakeRunner):
    """Stateful runner: ``xclip``/``wl-copy`` write, ``-o``/``wl-paste`` read."""

    def __init__(self, text: str = "previous", available: Sequence[str] = (), **kw: Any) -> None:
        super().__init__(available=set(available), **kw)
        self.clipboard = text
        self.window_class = "gedit"

    def __call__(self, cmd: Sequence[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        argv = [str(c) for c in cmd]
        self.calls.append(argv)
        self.inputs.append(kwargs.get("input"))
        writes = argv[0] in ("wl-copy", "xsel") or (argv[0] == "xclip" and "-o" not in argv)
        if writes and "--output" not in argv:
            self.clipboard = kwargs.get("input") or ""
            return subprocess.CompletedProcess(argv, 0, "", "")
        if argv[0] in ("wl-paste", "xclip", "xsel"):
            return subprocess.CompletedProcess(argv, 0, self.clipboard, "")
        if argv[:2] == ["xdotool", "getactivewindow"]:
            return subprocess.CompletedProcess(argv, 0, self.window_class + "\n", "")
        rc, out = self.responses.get(argv[0], (0, ""))
        return subprocess.CompletedProcess(argv, rc, out, "")

    def pastes(self) -> list[str]:
        return [
            " ".join(c)
            for c in self.calls
            if c[0] in ("xdotool", "wtype", "ydotool") and "getactivewindow" not in c
        ]


def fast_cfg(**output: Any) -> Config:
    defaults = {"restore_delay_ms": 0, "focus_settle_ms": 0}
    return Config(output=OutputSection(**{**defaults, **output}))


def inject(info: PlatformInfo, runner: ClipboardRunner, cfg: Config | None = None, **kw: Any):
    backends = select_backends(cfg or fast_cfg(), info, runner=runner, which=runner.which, **kw)
    return backends, backends.injector.inject("run pytest")


def test_x11_uses_xdotool() -> None:
    runner = ClipboardRunner(available=["xclip", "xdotool", "notify-send"])
    backends, result = inject(X11, runner)
    assert result == InjectResult("xdotool", True)
    assert runner.pastes() == ["xdotool key --clearmodifiers ctrl+v"]
    assert backends.hotkeys.name == "pynput"
    # escrita no clipboard pelo xclip (sessão X11), antes de colar
    assert ["xclip", "-selection", "clipboard"] in runner.calls


def test_x11_terminal_uses_ctrl_shift_v() -> None:
    runner = ClipboardRunner(available=["xclip", "xdotool"])
    runner.window_class = "Gnome-terminal"
    _backends, result = inject(X11, runner)
    assert result.pasted
    assert runner.pastes() == ["xdotool key --clearmodifiers ctrl+shift+v"]


def test_wayland_gnome_uses_ydotool_when_socket_present(tmp_path: Any) -> None:
    sock = tmp_path / ".ydotool_socket"
    runner = ClipboardRunner(available=["wl-copy", "wl-paste", "ydotool", "xdotool"])
    env = {"YDOTOOL_SOCKET": str(sock)}
    _b, no_socket = inject(GNOME_WAYLAND, runner, env=env)
    assert no_socket.method == "clipboard_only" and not no_socket.pasted  # sem ydotoold

    sock.write_text("")
    runner = ClipboardRunner(available=["wl-copy", "wl-paste", "ydotool", "xdotool"])
    backends, result = inject(GNOME_WAYLAND, runner, env=env)
    assert result == InjectResult("ydotool", True)
    assert runner.pastes() == ["ydotool key 29:1 47:1 47:0 29:0"]
    assert backends.hotkeys.name == "external"
    assert ["wl-copy"] in runner.calls  # Wayland: wl-copy antes do xclip (G15)


def test_wayland_wlroots_uses_wtype() -> None:
    runner = ClipboardRunner(available=["wl-copy", "wl-paste", "wtype", "ydotool"])
    backends, result = inject(HYPRLAND, runner, env={})
    assert result == InjectResult("wtype", True)
    assert runner.pastes() == ["wtype -M ctrl v -m ctrl"]
    assert backends.hotkeys.name == "external"


def test_fallback_clipboard_only_when_no_tool() -> None:
    runner = ClipboardRunner(available=["wl-copy", "wl-paste", "notify-send"])
    _b, result = inject(HYPRLAND, runner, env={})
    assert result == InjectResult("clipboard_only", False, "no_paste_backend")
    assert runner.clipboard == "run pytest"  # o texto ficou no clipboard
    assert any(c[0] == "notify-send" for c in runner.calls)  # e o usuário foi avisado


def test_output_mode_clipboard_only() -> None:
    runner = ClipboardRunner(available=["xclip", "xdotool"])
    _b, result = inject(X11, runner, fast_cfg(mode="clipboard"))
    assert result == InjectResult("clipboard_only", False)
    assert runner.pastes() == []
    assert runner.clipboard == "run pytest"  # copia e não restaura

    runner = ClipboardRunner(available=["xclip", "xdotool"])
    _b, none = inject(X11, runner, fast_cfg(mode="none"))
    assert none == InjectResult("none", False)
    assert runner.calls == [] and runner.clipboard == "previous"


def test_restores_previous_clipboard() -> None:
    runner = ClipboardRunner("previous content", available=["xclip", "xdotool"])
    _b, result = inject(X11, runner)
    assert result.pasted
    writes = [i for i in runner.inputs if i is not None]
    assert writes == ["run pytest", "previous content"]
    assert runner.clipboard == "previous content"


def test_no_restore_when_disabled() -> None:
    runner = ClipboardRunner(available=["xclip", "xdotool"])
    inject(X11, runner, fast_cfg(restore_clipboard=False))
    assert runner.clipboard == "run pytest"


class FakePaste:
    name = "xdotool"

    def __init__(self, on_send: Any = None, error: Exception | None = None) -> None:
        self.on_send, self.error, self.sent = on_send, error, []

    def available(self) -> bool:
        return True

    def send(self, combo: str) -> None:
        self.sent.append(combo)
        if self.on_send:
            self.on_send()
        if self.error:
            raise self.error


class FakePopup:
    def __init__(self, focused: bool, log: list[str]) -> None:
        self.focused, self.log = focused, log

    def has_focus(self) -> bool:
        return self.focused

    def hide(self) -> None:
        self.log.append("hide")
        self.focused = False


def test_hides_popup_before_paste() -> None:
    order: list[str] = []
    clipboard = FakeClipboard("before")
    paste = FakePaste(on_send=lambda: order.append("paste"))
    sleeps: list[float] = []

    def sleep(s: float) -> None:
        order.append(f"sleep {s:g}")
        sleeps.append(s)

    injector = Injector(
        clipboard,
        paste,
        notifier=type("N", (), {"notify": lambda *a: True})(),
        options=InjectorOptions(
            popup=FakePopup(True, order), focus_settle_ms=120, restore_delay_ms=400, sleep=sleep
        ),
    )
    assert injector.inject("text").pasted
    assert order[:3] == ["hide", "sleep 0.12", "paste"]  # esconde, espera, cola
    assert clipboard.writes == ["text", "before"]

    order.clear()
    unfocused = Injector(
        clipboard,
        FakePaste(on_send=lambda: order.append("paste")),
        notifier=type("N", (), {"notify": lambda *a: True})(),
        options=InjectorOptions(popup=FakePopup(False, order), sleep=lambda s: None),
    )
    unfocused.inject("x")
    assert order == ["paste"]  # sem foco no popup: não esconde nem espera


def test_does_not_restore_if_user_changed_clipboard() -> None:
    clipboard = FakeClipboard("before")

    def user_copies(_s: float) -> None:
        clipboard.text = "user copied something else"

    injector = Injector(
        clipboard,
        FakePaste(),
        notifier=type("N", (), {"notify": lambda *a: True})(),
        options=InjectorOptions(restore_delay_ms=400, sleep=user_copies),
    )
    assert injector.inject("text").pasted
    assert clipboard.text == "user copied something else"
    assert clipboard.writes == ["text"]


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (PasteError("xdotool_failed", "rc=1"), "xdotool_failed"),
        (RuntimeError("boom"), "RuntimeError"),
    ],
)
def test_paste_failure_keeps_text_in_clipboard(error: Exception, code: str) -> None:
    notes: list[str] = []
    clipboard = FakeClipboard("before")
    injector = Injector(
        clipboard,
        FakePaste(error=error),
        notifier=type("N", (), {"notify": lambda self, t, b: notes.append(t) or True})(),
        options=InjectorOptions(sleep=lambda s: None),
    )
    result = injector.inject("text")
    assert result == InjectResult("xdotool", False, code)
    assert clipboard.text == "text" and notes == ["Text copied"]


def test_clipboard_write_failure() -> None:
    injector = Injector(
        FakeClipboard(fail_write=True),
        FakePaste(),
        notifier=type("N", (), {"notify": lambda *a: True})(),
    )
    assert injector.inject("x") == InjectResult("clipboard_only", False, "clipboard_write_failed")
