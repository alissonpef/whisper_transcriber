"""AppController + state machine (Section 5.2, RF-01, RF-10, G8)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from tests.fakes import FakeLLM
from whisper_transcriber.app import DEBOUNCE_S, AppController, AppServices
from whisper_transcriber.desktop.base import InjectResult
from whisper_transcriber.history.store import SQLiteHistoryStore
from whisper_transcriber.pipelines.dictation import DictationResult
from whisper_transcriber.state import AppState, InvalidTransition, StateMachine

S = AppState


class Queue:
    """Manual executor: tasks only run when the test tells them to."""

    def __init__(self) -> None:
        self.tasks: list[Callable[[], None]] = []

    def __call__(self, task: Callable[[], None]) -> None:
        self.tasks.append(task)

    def run_all(self) -> None:
        while self.tasks:
            self.tasks.pop(0)()


class FakePipeline:
    def __init__(self, text: str = "run pytest") -> None:
        self.text = text
        self.on_partial: Any = None
        self.calls: list[str] = []
        self.fail_prepare: Exception | None = None

    def prepare(self) -> None:
        self.calls.append("prepare")
        if self.fail_prepare:
            raise self.fail_prepare

    def start(self) -> str:
        self.calls.append("start")
        return "s1"

    def stop(self, timeout_s: float | None = None) -> DictationResult:
        self.calls.append("stop")
        return DictationResult("s1", self.text, self.text, 1, 1, {}, 1.0, 16000, 16000, 0, 10, 20)

    def cancel(self) -> None:
        self.calls.append("cancel")


class FakeInjector:
    def __init__(self) -> None:
        self.injected: list[str] = []
        self.sessions = 0

    def begin_session(self) -> None:
        self.sessions += 1

    def inject(self, text: str) -> InjectResult:
        self.injected.append(text)
        return InjectResult("xdotool", True)


class FakeView:
    def __init__(self) -> None:
        self.states: list[AppState] = []
        self.text = ""
        self.partials: list[str] = []
        self.status: list[tuple[str, str]] = []
        self.shown: list[bool] = []
        self.undo: list[bool] = []

    def set_state(self, state: AppState, detail: str = "") -> None:
        self.states.append(state)

    def show_partial(self, text: str) -> None:
        self.partials.append(text)

    def append_final(self, text: str) -> None:
        self.text = f"{self.text} {text}".strip()

    def set_text(self, text: str) -> None:
        self.text = text

    def get_text(self) -> str:
        return self.text

    def set_rewrite_available(self, can_undo: bool) -> None:
        self.undo.append(can_undo)

    def show_window(self, focus: bool = False) -> None:
        self.shown.append(focus)

    def notify_status(self, text: str, kind: str = "info") -> None:
        self.status.append((kind, text))


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float = 1.0) -> None:
        self.now += seconds


def make(llm: Any = None, text: str = "run pytest"):  # type: ignore[no-untyped-def]
    ui, bg, clock = Queue(), Queue(), Clock()
    ctl = AppController(
        pipeline=FakePipeline(text),
        injector=FakeInjector(),
        view=FakeView(),
        schedule=ui,
        services=AppServices(background=bg, llm=llm, clock=clock),
    )
    return ctl, ui, bg, clock


def settle(ui: Queue, bg: Queue) -> None:
    while ui.tasks or bg.tasks:
        bg.run_all()
        ui.run_all()


def press(ctl: AppController, ui: Queue, clock: Clock, action: str = "dictate") -> str:
    clock.advance()
    reply = ctl.trigger(action)
    ui.run_all()
    return reply


def test_toggle_dictate_cycle() -> None:
    ctl, ui, bg, clock = make()
    assert ctl.state is S.LOADING
    ctl.load()
    settle(ui, bg)
    assert ctl.state is S.IDLE

    assert press(ctl, ui, clock) == "IDLE"  # IPC replies with the current state.
    assert ctl.state is S.RECORDING_DICTATE
    assert ctl.pipeline.calls == ["prepare", "start"]
    assert ctl.injector.sessions == 1
    assert ctl.view.shown == [False]  # RF-35: appears without stealing focus.

    press(ctl, ui, clock)
    assert ctl.state is S.FINALIZING
    settle(ui, bg)
    assert ctl.state is S.IDLE
    assert ctl.injector.injected == ["run pytest"]
    assert ctl.view.text == "run pytest"
    assert ctl.view.states == [S.IDLE, S.RECORDING_DICTATE, S.FINALIZING, S.OUTPUT, S.IDLE]
    assert ("success", "✓ Text pasted") in ctl.view.status


def test_triggers_ignored_while_finalizing() -> None:
    ctl, ui, bg, clock = make()
    ctl.load()
    settle(ui, bg)
    press(ctl, ui, clock)
    press(ctl, ui, clock)
    assert ctl.state is S.FINALIZING
    for action in ("dictate", "dictate", "ask"):
        press(ctl, ui, clock, action)
        assert ctl.state is S.FINALIZING
    bg.run_all()  # stop() termina
    ui.run_all()
    assert ctl.state is S.OUTPUT
    press(ctl, ui, clock)  # OUTPUT is also ignored.
    assert ctl.state is S.OUTPUT
    settle(ui, bg)
    assert ctl.state is S.IDLE
    assert ctl.pipeline.calls.count("start") == 1
    assert ctl.injector.injected == ["run pytest"]


def test_debounce_ignores_double_trigger() -> None:
    """G8: global shortcut + Tk binding arriving together perform only 1 toggle."""
    ctl, ui, bg, clock = make()
    ctl.load()
    settle(ui, bg)
    clock.advance()
    ctl.trigger("dictate")
    clock.advance(DEBOUNCE_S / 3)
    ctl.trigger("dictate")
    ui.run_all()
    assert ctl.state is S.RECORDING_DICTATE
    assert ctl.pipeline.calls.count("start") == 1 and "stop" not in ctl.pipeline.calls


def test_trigger_during_loading_starts_when_ready() -> None:
    ctl, ui, bg, clock = make()
    ctl.load()
    press(ctl, ui, clock)
    assert ctl.state is S.LOADING and ctl.pending_record
    settle(ui, bg)
    assert ctl.state is S.RECORDING_DICTATE


def test_cancel_discards_recording() -> None:
    ctl, ui, bg, clock = make()
    ctl.load()
    settle(ui, bg)
    press(ctl, ui, clock)
    press(ctl, ui, clock, "cancel")
    assert ctl.state is S.IDLE
    assert ctl.pipeline.calls[-1] == "cancel"
    assert ctl.injector.injected == []


def test_empty_result_returns_to_idle_without_output() -> None:
    ctl, ui, bg, clock = make(text="")
    ctl.load()
    settle(ui, bg)
    press(ctl, ui, clock)
    press(ctl, ui, clock)
    settle(ui, bg)
    assert ctl.state is S.IDLE and ctl.injector.injected == []


def test_load_failure_goes_to_error_and_retries() -> None:
    ctl, ui, bg, clock = make()
    ctl.pipeline.fail_prepare = RuntimeError("no model")
    ctl.load()
    settle(ui, bg)
    assert ctl.state is S.ERROR and ctl.load_error == "no model"
    ctl.pipeline.fail_prepare = None
    press(ctl, ui, clock)  # dictate in ERROR retries loading and records.
    settle(ui, bg)
    assert ctl.state is S.RECORDING_DICTATE


def test_unknown_action_and_ping() -> None:
    ctl, ui, _bg, _clock = make()
    with pytest.raises(ValueError):
        ctl.trigger("rm -rf")
    assert ctl.trigger("ping") == "LOADING" and ui.tasks == []


def test_rewrite_error_keeps_original() -> None:
    llm = FakeLLM(tokens=["Partial ", "text"], error=RuntimeError("CUDA OOM"), error_after=1)
    ctl, ui, bg, _clock = make(llm=llm)
    ctl.load()
    settle(ui, bg)
    ctl.view.set_text("run pi test in container")
    assert ctl.start_rewrite()
    settle(ui, bg)
    assert ctl.view.text == "run pi test in container"  # original intacto
    assert not ctl.rewrite.running and not ctl.rewrite.can_undo
    assert ctl.view.status[-1][0] == "error"


def test_rewrite_success_and_undo() -> None:
    ctl, ui, bg, _clock = make(llm=FakeLLM(tokens=["Run ", "pytest in the container."]))
    ctl.load()
    settle(ui, bg)
    ctl.view.set_text("run pi test in container")
    assert ctl.start_rewrite()
    assert not ctl.start_rewrite()  # uma reescrita por vez
    settle(ui, bg)
    assert ctl.view.text == "Run pytest in the container."
    assert ctl.rewrite.original == "run pi test in container"
    assert ctl.view.undo[-1] is True
    assert ctl.undo_rewrite()
    assert ctl.view.text == "run pi test in container"
    assert not ctl.undo_rewrite()


def test_rewrite_requires_llm_and_text() -> None:
    ctl, ui, bg, _clock = make(llm=None)
    ctl.load()
    settle(ui, bg)
    ctl.view.set_text("x")
    assert not ctl.start_rewrite()
    ctl2, ui2, bg2, _ = make(llm=FakeLLM())
    ctl2.load()
    settle(ui2, bg2)
    assert not ctl2.start_rewrite()  # No text.


def test_state_machine_rejects_invalid_transition() -> None:
    machine = StateMachine()
    with pytest.raises(InvalidTransition):
        machine.to(S.RECORDING_DICTATE)
    machine.to(S.IDLE)
    assert machine.can(S.RECORDING_DICTATE) and not machine.can(S.OUTPUT)


def test_finalize_failure_returns_to_idle() -> None:
    """Regression: stop() error reaches the UI (lambda must not depend on `exc`)."""
    ctl, ui, bg, clock = make()
    ctl.load()
    settle(ui, bg)
    press(ctl, ui, clock)

    def broken_stop(timeout_s: float | None = None) -> DictationResult:
        raise TimeoutError("STT did not finish in time")

    ctl.pipeline.stop = broken_stop  # type: ignore[method-assign]
    press(ctl, ui, clock)
    settle(ui, bg)
    assert ctl.state is S.IDLE
    assert ctl.view.status[-1] == ("error", "Transcription error: STT did not finish in time")


class _Runtime:
    model, device, compute_type = "small", "cuda", "float16"


def _with_history(tmp_path: Any) -> tuple[AppController, Queue, Queue, Clock, Any]:

    ctl, ui, bg, clock = make()
    ctl.pipeline.stt = type("Stt", (), {"runtime": _Runtime()})()
    ctl.history = SQLiteHistoryStore(tmp_path / "h.sqlite3")
    ctl.load()
    settle(ui, bg)
    return ctl, ui, bg, clock, ctl.history


def _dictate_once(ctl: AppController, ui: Queue, bg: Queue, clock: Clock) -> None:
    press(ctl, ui, clock)
    press(ctl, ui, clock)
    settle(ui, bg)


def test_dictation_recorded_in_history(tmp_path: Any) -> None:
    ctl, ui, bg, clock, store = _with_history(tmp_path)
    _dictate_once(ctl, ui, bg, clock)
    entry = store.last()
    assert entry is not None
    assert (entry.kind, entry.text, entry.stt_model, entry.device) == (
        "dictation",
        "run pytest",
        "small",
        "cuda",
    )
    assert entry.latency_ms == 20 and entry.audio_secs == 1.0
    assert ctl.injector.injected == ["run pytest"]  # Pasted before recording history.
    store.close()


def test_incognito_toggle_skips_history(tmp_path: Any) -> None:
    ctl, ui, bg, clock, store = _with_history(tmp_path)
    ctl.set_incognito(True)
    _dictate_once(ctl, ui, bg, clock)
    assert store.count() == 0
    ctl.set_incognito(False)
    _dictate_once(ctl, ui, bg, clock)
    assert store.count() == 1
    store.close()


def test_history_failure_does_not_break_dictation(tmp_path: Any) -> None:
    ctl, ui, bg, clock, store = _with_history(tmp_path)
    store.close()  # Closed database: add() fails.
    _dictate_once(ctl, ui, bg, clock)
    assert ctl.state is S.IDLE
    assert ctl.injector.injected == ["run pytest"]


def test_late_rewrite_callback_does_not_erase_newer_text() -> None:
    """Regression: late rewrite callback does not erase newer dictation/answer."""
    ctl, ui, bg, clock = make(llm=FakeLLM(tokens=["Rewritten ", "text."]), text="new dictation")
    ctl.load()
    settle(ui, bg)
    ctl.view.set_text("run pi test")
    assert ctl.start_rewrite()
    rewrite_work = bg.tasks.pop(0)  # LLM is still evaluating the prompt.
    press(ctl, ui, clock)  # novo ditado cancela a reescrita
    press(ctl, ui, clock)
    settle(ui, bg)
    assert "new dictation" in ctl.view.text and ctl.state is S.IDLE
    errors_before = [s for s in ctl.view.status if s[0] == "error"]

    rewrite_work()  # Only now does the old worker finish (sees cancel) and schedule callback.
    ui.run_all()

    assert "new dictation" in ctl.view.text  # Not overwritten by the original text.
    assert [s for s in ctl.view.status if s[0] == "error"] == errors_before
    assert not ctl.rewrite.running
