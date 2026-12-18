"""Application state machine (Section 5.2)."""

from __future__ import annotations

import threading
from collections.abc import Callable
from enum import StrEnum

from whisper_transcriber.logging_setup import get_logger

log = get_logger("state")


class AppState(StrEnum):
    LOADING = "LOADING"
    IDLE = "IDLE"
    RECORDING_DICTATE = "RECORDING_DICTATE"
    RECORDING_ASK = "RECORDING_ASK"
    FINALIZING = "FINALIZING"
    OUTPUT = "OUTPUT"
    THINKING = "THINKING"
    SPEAKING = "SPEAKING"
    ERROR = "ERROR"


S = AppState
TRANSITIONS: dict[AppState, frozenset[AppState]] = {
    S.LOADING: frozenset({S.IDLE, S.ERROR}),
    S.IDLE: frozenset({S.RECORDING_DICTATE, S.RECORDING_ASK, S.LOADING}),
    S.RECORDING_DICTATE: frozenset({S.FINALIZING, S.IDLE}),
    S.RECORDING_ASK: frozenset({S.FINALIZING, S.IDLE}),
    S.FINALIZING: frozenset({S.OUTPUT, S.THINKING, S.IDLE}),
    S.OUTPUT: frozenset({S.IDLE}),
    S.THINKING: frozenset({S.SPEAKING, S.IDLE}),
    S.SPEAKING: frozenset({S.IDLE}),
    S.ERROR: frozenset({S.LOADING}),
}
RECORDING = frozenset({S.RECORDING_DICTATE, S.RECORDING_ASK})
BUSY = frozenset({S.FINALIZING, S.OUTPUT})


class InvalidTransition(RuntimeError):
    pass


class StateMachine:
    def __init__(self, initial: AppState = AppState.LOADING) -> None:
        self._state = initial
        self._lock = threading.Lock()
        self._listeners: list[Callable[[AppState, AppState], None]] = []

    @property
    def state(self) -> AppState:
        return self._state

    def subscribe(self, listener: Callable[[AppState, AppState], None]) -> None:
        self._listeners.append(listener)

    def can(self, target: AppState) -> bool:
        return target in TRANSITIONS[self._state]

    def to(self, target: AppState) -> AppState:
        with self._lock:
            source = self._state
            if target not in TRANSITIONS[source]:
                raise InvalidTransition(f"{source.value} → {target.value}")
            self._state = target
        log.info("state: %s -> %s", source.value, target.value)  # Do not log session content.
        for listener in list(self._listeners):
            try:
                listener(source, target)
            except Exception:
                log.exception("state listener failed")
        return source
