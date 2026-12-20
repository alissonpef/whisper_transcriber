"""Shared types, constants, and protocols for :mod:`whisper_transcriber.app`."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Protocol

from whisper_transcriber.history.store import HistoryStore
from whisper_transcriber.llm.base import LLMClient
from whisper_transcriber.pipelines.ask import AskPipeline
from whisper_transcriber.state import AppState

DEBOUNCE_S = 0.3
TRIGGER_ACTIONS = ("dictate", "ask", "ask-clipboard", "cancel", "show", "ping")
ANSWERING = frozenset({AppState.THINKING, AppState.SPEAKING})

Task = Callable[[], None]


class AppView(Protocol):
    """What the controller asks from the UI (the Tk popup, or a fake in tests)."""

    def set_state(self, state: AppState, detail: str = "") -> None: ...
    def show_partial(self, text: str) -> None: ...
    def append_final(self, text: str) -> None: ...
    def set_text(self, text: str) -> None: ...
    def get_text(self) -> str: ...
    def set_rewrite_available(self, can_undo: bool) -> None: ...
    def show_window(self, focus: bool = False) -> None: ...
    def notify_status(self, text: str, kind: str = "info") -> None: ...


class ClipboardReader(Protocol):
    def read(self) -> str: ...


@dataclass(slots=True)
class AskSession:
    number: int
    with_clipboard: bool
    cancel: threading.Event
    clipboard: str | None = None
    clipboard_ready: threading.Event | None = None
    question: str = ""
    audio_secs: float = 0.0


def format_answer(question: str, answer: str) -> str:
    return f"Q: {question}\n\nA: {answer}".rstrip()


@dataclass(slots=True)
class RewriteState:
    original: str = ""
    buffer: str = ""
    running: bool = False
    can_undo: bool = False


def _thread(task: Task) -> None:
    threading.Thread(target=task, daemon=True, name="app-worker").start()


@dataclass(slots=True)
class AppServices:
    background: Callable[[Task], None] = _thread
    llm: LLMClient | None = None
    history: HistoryStore | None = None
    ask: AskPipeline | None = None
    clipboard: ClipboardReader | None = None
    rewrite_temperature: float = 0.3
    rewrite_max_tokens: int = 1024
    clock: Callable[[], float] = time.monotonic
    on_quit: Callable[[], None] | None = None
    session_info: Mapping[str, str] | None = None
