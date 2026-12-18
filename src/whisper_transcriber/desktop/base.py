"""Platform layer: Protocols shared across all 3 OSes (Section 5.6).

Protocols do not change between OSes; only implementations in ``desktop/<os>/`` do.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol

if TYPE_CHECKING:
    from whisper_transcriber.desktop.injector import Injector

APP_ID = "whisper-transcriber"

OSName = Literal["linux", "windows", "macos"]
SessionType = Literal["x11", "wayland", "windows", "quartz", "unknown"]


@dataclass(frozen=True, slots=True)
class PlatformInfo:
    os: OSName
    arch: str
    session: SessionType
    desktop: str = ""
    elevated: bool = False
    os_version: str = ""


PasteMethod = Literal[
    "xdotool",
    "wtype",
    "ydotool",
    "sendinput",
    "pynput",
    "cgevent",
    "osascript",
    "clipboard_only",
    "none",
]


@dataclass(frozen=True, slots=True)
class InjectResult:
    method: PasteMethod
    pasted: bool  # Sending paste does not guarantee the target accepted it.
    error: str | None = None


class Clipboard(Protocol):
    def read(self) -> str: ...

    def write(self, text: str) -> bool: ...


class PasteKeystroke(Protocol):
    @property
    def name(self) -> PasteMethod: ...

    def available(self) -> bool: ...

    def send(self, combo: str) -> None: ...


class TextInjector(Protocol):
    def inject(self, text: str) -> InjectResult: ...


HotkeyAction = Literal["dictate", "ask", "ask-clipboard", "cancel"]
HotkeyBackendName = Literal["registerhotkey", "pynput", "external"]


class HotkeyBackend(Protocol):
    @property
    def name(self) -> HotkeyBackendName: ...

    def start(
        self,
        bindings: Mapping[HotkeyAction, str],
        on_trigger: Callable[[HotkeyAction], None],
        /,
    ) -> list[str]: ...

    def stop(self) -> None: ...


class Notifier(Protocol):
    def notify(self, title: str, body: str, /) -> bool: ...


class AutostartError(RuntimeError):
    """The OS could not register or remove autostart."""


class Autostart(Protocol):
    def enable(self, command: Sequence[str]) -> Path | str: ...

    def disable(self) -> bool: ...

    def status(self) -> bool: ...


@dataclass(frozen=True, slots=True)
class Backends:
    info: PlatformInfo
    clipboard: Clipboard
    injector: Injector
    hotkeys: HotkeyBackend
    notifier: Notifier
    autostart: Autostart
    notes: tuple[str, ...] = ()  # Backend selection rationale for ``wt doctor``.


class PasteError(RuntimeError):
    """Paste keystroke was not sent (``code`` goes to ``InjectResult.error``)."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code


class PopupFocus(Protocol):
    """What the injector needs to know about the popup (RF-35)."""

    def has_focus(self) -> bool: ...

    def hide(self) -> None: ...
