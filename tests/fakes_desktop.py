"""Desktop, subprocess, and Whisper fakes shared across tests."""

from __future__ import annotations

import queue
import subprocess
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar


class FakeClipboard:
    def __init__(self, text: str = "", *, fail_write: bool = False) -> None:
        self.text = text
        self.fail_write = fail_write
        self.writes: list[str] = []
        self.reads = 0

    def read(self) -> str:
        self.reads += 1
        return self.text

    def write(self, text: str) -> bool:
        if self.fail_write:
            return False
        self.writes.append(text)
        self.text = text
        return True


@dataclass
class FakeRunner:
    """Captures subprocess commands. ``responses`` maps binary -> (rc, stdout)."""

    responses: dict[str, tuple[int, str]] = field(default_factory=dict)
    available: set[str] = field(default_factory=set)
    calls: list[list[str]] = field(default_factory=list)
    inputs: list[str | None] = field(default_factory=list)

    def __call__(self, cmd: Sequence[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        argv = [str(c) for c in cmd]
        self.calls.append(argv)
        self.inputs.append(kwargs.get("input"))
        rc, out = self.responses.get(argv[0], (0, ""))
        if kwargs.get("check") and rc != 0:
            raise subprocess.CalledProcessError(rc, argv, out, "")
        return subprocess.CompletedProcess(argv, rc, out, "")

    def which(self, name: str) -> str | None:
        return f"/usr/bin/{name}" if name in self.available else None

    def commands(self) -> list[str]:
        return [" ".join(c) for c in self.calls]


class FakeWin32:
    """Records ``user32`` calls used by Windows backends."""

    WM_HOTKEY = 0x0312
    WM_QUIT = 0x0012

    def __init__(
        self,
        *,
        sendinput_result: int | None = None,
        register_ok: bool = True,
        held_keys: Sequence[int] = (),
        foreground: int = 0x1234,
    ) -> None:
        self.sendinput_result = sendinput_result
        self.register_ok = register_ok
        self.held_keys = set(held_keys)
        self.foreground = foreground
        self.send_input_calls: list[tuple[int, list[tuple[int, int]], int]] = []
        self.registered: list[tuple[int, int, int]] = []
        self.unregistered: list[int] = []
        self.posted: list[tuple[int, int]] = []
        self.busy_combos: set[tuple[int, int]] = set()
        self.messages: queue.Queue[tuple[int, int]] = queue.Queue()
        self.thread_ids: list[int] = []

    def SendInput(self, count: int, inputs: Any, size: int) -> int:
        events = [(inputs[i].ki.wVk, inputs[i].ki.dwFlags) for i in range(count)]
        self.send_input_calls.append((count, events, size))
        return count if self.sendinput_result is None else self.sendinput_result

    def RegisterHotKey(self, hwnd: Any, hotkey_id: int, mods: int, vk: int) -> bool:
        ok = self.register_ok and (mods & ~0x4000, vk) not in self.busy_combos
        if ok:
            self.registered.append((hotkey_id, mods, vk))
        return ok

    def UnregisterHotKey(self, hwnd: Any, hotkey_id: int) -> bool:
        self.unregistered.append(hotkey_id)
        return True

    def GetAsyncKeyState(self, vk: int) -> int:
        return -32768 if vk in self.held_keys else 0

    def GetForegroundWindow(self) -> int:
        return self.foreground

    def PostThreadMessageW(self, thread_id: int, msg: int, wparam: int, lparam: int) -> bool:
        self.posted.append((thread_id, msg))
        self.messages.put((msg, wparam))
        return True

    def GetMessageW(self, lpmsg: Any, hwnd: Any, fmin: int, fmax: int) -> int:
        message, wparam = self.messages.get(timeout=5)
        msg = lpmsg._obj  # ctypes.byref(MSG())
        msg.message = message
        msg.wParam = wparam
        return 0 if message == self.WM_QUIT else 1

    def GetCurrentThreadId(self) -> int:
        self.thread_ids.append(threading.get_ident())
        return threading.get_ident() & 0xFFFFFFFF

    def press_hotkey(self, hotkey_id: int) -> None:
        """Simulates Windows delivering ``WM_HOTKEY`` on the registering thread's queue."""
        self.messages.put((self.WM_HOTKEY, hotkey_id))


class FakeQuartz:
    """Records Quartz (CGEvent) calls used by the macOS backend."""

    kCGHIDEventTap = 0
    kCGEventFlagMaskCommand = 1 << 20

    def __init__(self) -> None:
        self.posted: list[dict[str, Any]] = []

    def CGEventCreateKeyboardEvent(self, source: Any, keycode: int, down: bool) -> dict[str, Any]:
        return {"keycode": keycode, "down": down, "flags": 0}

    def CGEventSetFlags(self, event: dict[str, Any], flags: int) -> None:
        event["flags"] = flags

    def CGEventPost(self, tap: int, event: dict[str, Any]) -> None:
        self.posted.append({"tap": tap, **event})


@dataclass
class FakeWhisperSegment:
    text: str
    no_speech_prob: float = 0.05
    avg_logprob: float = -0.3


class FakeTokenizerEncoding:
    def __init__(self, ids: list[int]) -> None:
        self.ids = ids


class FakeHfTokenizer:
    """Mimics ``tokenizers.Tokenizer``: 1 token per word + 1 per comma."""

    def encode(self, text: str, add_special_tokens: bool = True) -> FakeTokenizerEncoding:
        n = len(text.replace(",", " , ").split())
        return FakeTokenizerEncoding(list(range(n + (2 if add_special_tokens else 0))))


class FakeWhisperModel:
    """Mimics ``faster_whisper.WhisperModel`` (constructor + generator ``transcribe``).

    ``fail_on``: ``{"cuda": "message"}`` makes that device fail; ``fail_at`` selects when
    (``"init"``, ``"warmup"`` = 1st transcription, ``"runtime"`` = 2nd onward).
    """

    instances: ClassVar[list[FakeWhisperModel]] = []

    def __init__(
        self,
        model: str,
        *,
        device: str = "auto",
        compute_type: str = "default",
        local_files_only: bool = False,
        **options: Any,
    ) -> None:
        allowed = {"download_root", "revision", "texts", "fail_on", "fail_at", "cached"}
        unknown = set(options) - allowed
        if unknown:
            raise TypeError(f"Unexpected FakeWhisperModel options: {', '.join(sorted(unknown))}")
        self.model = model
        self.device = device
        self.compute_type = compute_type
        self.local_files_only = local_files_only
        self.revision: str | None = options.get("revision")
        self.texts = list(options.get("texts", ("text",)))
        self.fail_on = dict(options.get("fail_on") or {})
        self.fail_at = str(options.get("fail_at", "init"))
        cached = bool(options.get("cached", True))
        self.calls: list[dict[str, Any]] = []
        self.hf_tokenizer = FakeHfTokenizer()
        if local_files_only and not cached:
            raise FileNotFoundError("Cannot find an appropriate cached snapshot folder")
        if device in self.fail_on and self.fail_at == "init":
            raise RuntimeError(self.fail_on[device])
        FakeWhisperModel.instances.append(self)

    def transcribe(
        self, audio: Any, **kwargs: Any
    ) -> tuple[Iterator[FakeWhisperSegment], dict[str, Any]]:
        self.calls.append(kwargs)
        n = len(self.calls)
        should_fail = self.device in self.fail_on and (
            self.fail_at == "warmup" or (self.fail_at == "runtime" and n >= 2)
        )

        def gen() -> Iterator[FakeWhisperSegment]:
            if should_fail:  # Like CTranslate2, the error surfaces while consuming the generator.
                raise RuntimeError(self.fail_on[self.device])
            text = self.texts[min(n - 1, len(self.texts) - 1)] if self.texts else ""
            if text:
                yield FakeWhisperSegment(text)

        return gen(), {"language": kwargs.get("language")}


def whisper_factory(**defaults: Any) -> Callable[..., FakeWhisperModel]:
    """Factory with fixed parameters for ``FasterWhisperSTT(model_factory=...)``."""
    built: list[FakeWhisperModel] = []

    def factory(model: str, **kwargs: Any) -> FakeWhisperModel:
        instance = FakeWhisperModel(model, **{**defaults, **kwargs})
        built.append(instance)
        return instance

    factory.built = built  # type: ignore[attr-defined]
    return factory


def make_env(overrides: Mapping[str, str] | None = None) -> dict[str, str]:
    """Minimal environment for simulating desktop sessions."""
    return dict(overrides or {})
