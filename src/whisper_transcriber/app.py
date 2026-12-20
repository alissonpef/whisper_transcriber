"""AppController: state, dictation, output, and rewrite, without depending on Tk (T1.12).

Everything that mutates state runs on the UI thread (``schedule``); slow work (loading
models, finalizing recording, pasting, rewriting) runs in ``background``. External entry
points (hotkeys, IPC, signals) call :meth:`AppController.trigger`, which is thread-safe
and only enqueues.

Section 5.2 rules:

- triggers in ``FINALIZING``/``OUTPUT`` are ignored, and there is a 300 ms debounce between
  identical triggers (G8: global hotkey and Tk binding firing together);
- ``cancel`` during recording discards the session;
- rewriting never destroys the original (RF-10): raw text is kept and "Undo" restores
  it; on error the original returns;
- Ask (RF-16..RF-21): the same hotkey starts and stops recording; during
  ``THINKING``/``SPEAKING`` it (or ``cancel``/Esc) interrupts LLM and voice. ``dictate``
  in those states = cancel + new dictation. Each question has a session number: results
  from a cancelled session arriving later are ignored.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

from whisper_transcriber.app_flows import (
    answer_status,
    apply_rewrite_done,
    apply_rewrite_failed,
    finalize_abandoned_rewrite,
    log_dictation_end,
    read_clipboard_async,
    run_ask_worker,
    run_load_worker,
    run_output_worker,
    run_rewrite_worker,
    run_stop_worker,
)
from whisper_transcriber.app_types import (
    ANSWERING,
    DEBOUNCE_S,
    TRIGGER_ACTIONS,
    AppServices,
    AppView,
    AskSession,
    ClipboardReader,
    RewriteState,
    Task,
    format_answer,
)
from whisper_transcriber.desktop.base import InjectResult, TextInjector
from whisper_transcriber.logging_setup import get_logger
from whisper_transcriber.pipelines.ask import AskResult
from whisper_transcriber.pipelines.dictation import DictationPipeline, DictationResult
from whisper_transcriber.state import BUSY, RECORDING, AppState, StateMachine

log = get_logger("app")

__all__ = [
    "ANSWERING",
    "DEBOUNCE_S",
    "TRIGGER_ACTIONS",
    "AppController",
    "AppServices",
    "AppView",
    "AskSession",
    "ClipboardReader",
    "RewriteState",
    "Task",
    "format_answer",
]


class AppController:
    def __init__(
        self,
        *,
        pipeline: DictationPipeline,
        injector: TextInjector,
        view: AppView,
        schedule: Callable[[Task], None],
        services: AppServices | None = None,
    ) -> None:
        services = services or AppServices()
        self.pipeline = pipeline
        self.injector = injector
        self.view = view
        self.schedule = schedule
        self.background = services.background
        self.llm = services.llm
        self.history = services.history
        self.ask = services.ask
        self.clipboard = services.clipboard
        self.rewrite_temperature = services.rewrite_temperature
        self.rewrite_max_tokens = services.rewrite_max_tokens
        self.clock = services.clock
        self.on_quit = services.on_quit
        self.session_info = dict(services.session_info or {})
        self.machine = StateMachine(AppState.LOADING)
        self.machine.subscribe(lambda _old, new: self.view.set_state(new))
        self.rewrite = RewriteState()
        self.pending_record = False
        self.last_result: DictationResult | None = None
        self.last_inject: InjectResult | None = None
        self.load_error: str | None = None
        self.load_started = False
        self._last_trigger: dict[str, float] = {}
        self._rewrite_cancel = threading.Event()
        self._ask_counter = 0
        self.ask_session: AskSession | None = None
        self.last_answer: AskResult | None = None
        pipeline.on_partial = self._partial_from_worker

    @property
    def state(self) -> AppState:
        return self.machine.state

    def load(self) -> None:
        self.load_started = True
        if self.state is AppState.ERROR:
            self.machine.to(AppState.LOADING)
        self.background(lambda: run_load_worker(self.pipeline, self.schedule, self._loaded))

    def _loaded(self, error: str | None) -> None:
        if error is not None:
            self.load_error = error
            self.machine.to(AppState.ERROR)
            self.view.notify_status(f"Error loading model: {error}", "error")
            return
        self.load_error = None
        self.machine.to(AppState.IDLE)
        if self.ask is not None:  # Warm Ask voice/LLM after dictation is already ready.
            self.background(self.ask.prepare)
        if self.pending_record:
            self.pending_record = False
            self._start_dictation()

    def trigger(self, action: str) -> str:
        """Enqueue the action on the UI thread; return the current state (for IPC)."""
        if action not in TRIGGER_ACTIONS:
            raise ValueError(f"unknown action: {action}")
        if action != "ping":
            self.schedule(lambda: self.handle(action))
        return self.state.value

    def toggle_from_popup(self, mode: str) -> None:
        """Start the selected mode or stop the active recording or answer."""
        state = self.state
        if state is AppState.RECORDING_DICTATE:
            self._stop_dictation()
        elif state is AppState.RECORDING_ASK:
            self._stop_ask()
        elif state in ANSWERING:
            self._cancel()
        else:
            self.handle(mode)

    def handle(self, action: str) -> None:
        now = self.clock()
        if action in ("dictate", "ask", "ask-clipboard"):
            last = self._last_trigger.get(action)
            self._last_trigger[action] = now
            if last is not None and now - last < DEBOUNCE_S:
                log.info("trigger %s ignored (debounce)", action)
                return
        state = self.state
        if action == "show":
            self.view.show_window(focus=True)
        elif action == "cancel":
            self._cancel()
        elif action == "dictate":
            self._dictate(state)
        elif action in ("ask", "ask-clipboard"):
            self._ask(state, with_clipboard=action == "ask-clipboard")

    def _dictate(self, state: AppState) -> None:
        if state in BUSY:
            log.info("trigger dictate ignored in %s", state.value)
            return
        if state is AppState.LOADING:
            self.pending_record = True
            self.view.show_window(focus=False)
            if not self.load_started:  # app.preload = false: load on first use.
                self.load()
            return
        if state is AppState.ERROR:
            self.pending_record = True
            self.load()
            return
        if state is AppState.RECORDING_DICTATE:
            self._stop_dictation()
            return
        if state in RECORDING:
            return
        if state in ANSWERING:
            self._cancel()
        self._start_dictation()

    def _start_dictation(self) -> None:
        if self.rewrite.running:
            self._rewrite_cancel.set()
        begin = getattr(self.injector, "begin_session", None)
        if callable(begin):
            begin()
        try:
            self.pipeline.start()
        except Exception as exc:  # Keep microphone startup failures inside this boundary.
            log.exception("Microphone startup failed (%s)", type(exc).__name__, exc_info=False)
            self.view.notify_status(f"Microphone unavailable: {exc}", "error")
            return
        self.machine.to(AppState.RECORDING_DICTATE)
        self.view.show_window(focus=False)  # RF-35: overlay without stealing focus.

    def _stop_dictation(self) -> None:
        self.machine.to(AppState.FINALIZING)
        self.background(
            lambda: run_stop_worker(
                self.pipeline,
                self.schedule,
                self._finalized,
                self._finalize_failed,
                "Dictation finalization",
            )
        )

    def _finalize_failed(self, message: str) -> None:
        self.machine.to(AppState.IDLE)
        self.view.notify_status(f"Transcription error: {message}", "error")

    def _finalized(self, result: DictationResult) -> None:
        self.last_result = result
        if not result.samples_ok or result.dropped_blocks:
            log.warning(
                "samples: captured=%d segmented=%d dropped_blocks=%d",
                result.samples_captured,
                result.samples_segmented,
                result.dropped_blocks,
            )
        log.info(
            "dictation: %.1f s audio, %d segments, finalized in %d ms",
            result.audio_secs,
            result.segments,
            result.finalize_ms,
        )
        self.machine.to(AppState.OUTPUT)
        text = result.text
        if not text:
            log_dictation_end(self.session_info, self.pipeline, result, "none")
            self.view.notify_status("Nothing was transcribed", "info")
            self.machine.to(AppState.IDLE)
            return
        self.view.append_final(text)
        self.rewrite.can_undo = False
        self.view.set_rewrite_available(False)

        self.background(
            lambda: run_output_worker(
                injector=self.injector,
                text=text,
                result=result,
                history=self.history,
                pipeline=self.pipeline,
                schedule=self.schedule,
                on_done=self._output_done,
            )
        )

    def set_incognito(self, enabled: bool) -> None:
        """RF-26: subsequent sessions are not saved to history (does not persist across runs)."""
        if self.history is not None:
            self.history.incognito = enabled
        log.info("incognito mode %s", "on" if enabled else "off")

    def _output_done(self, outcome: InjectResult) -> None:
        self.last_inject = outcome
        if self.last_result is not None:
            log_dictation_end(self.session_info, self.pipeline, self.last_result, outcome.method)
        if outcome.pasted:
            self.view.notify_status("✓ Text pasted", "success")
        elif outcome.method == "clipboard_only" or outcome.error:
            self.view.notify_status("✓ Copied to clipboard", "success")
        self.machine.to(AppState.IDLE)

    def _cancel(self) -> None:
        state = self.state
        self.pending_record = False
        if state in RECORDING:
            self.pipeline.cancel()
            self.ask_session = None
            self.machine.to(AppState.IDLE)
            self.view.notify_status("Recording discarded", "info")
        elif state in ANSWERING:
            self._stop_answer()
            self.view.notify_status("Answer interrupted", "info")
        if self.rewrite.running:
            self._rewrite_cancel.set()

    def _ask(self, state: AppState, *, with_clipboard: bool) -> None:
        if state in ANSWERING:  # RF-21: the Ask shortcut interrupts the answer.
            self._cancel()
            return
        if state is AppState.RECORDING_ASK:
            self._stop_ask()
            return
        if state in BUSY or state is AppState.RECORDING_DICTATE:
            log.info("trigger ask ignored in %s", state.value)
            return
        if self.ask is None:
            self.view.notify_status("Ask unavailable: no LLM (local or Gemini)", "error")
            return
        if state is AppState.LOADING:
            self.view.show_window(focus=False)
            self.view.notify_status("Please wait: loading speech model", "info")
            if not self.load_started:
                self.load()
            return
        if state is AppState.ERROR:
            self.load()
            return
        self._start_ask(with_clipboard)

    def _start_ask(self, with_clipboard: bool) -> None:
        if self.ask is None:
            raise RuntimeError("invalid runtime state: expected self.ask is not None")
        if self.rewrite.running:
            self._rewrite_cancel.set()
        try:
            self.pipeline.start()
        except Exception as exc:  # Keep question recording startup failures inside this boundary.
            log.exception(
                "Question recording startup failed (%s)", type(exc).__name__, exc_info=False
            )
            self.view.notify_status(f"Microphone unavailable: {exc}", "error")
            return
        self._ask_counter += 1
        session = AskSession(self._ask_counter, with_clipboard, threading.Event())
        self.ask_session = session
        if self.ask.include_clipboard(with_clipboard) and self.clipboard is not None:
            read_clipboard_async(self.background, session, self.clipboard)
        self.view.set_text("")
        self.machine.to(AppState.RECORDING_ASK)
        self.view.show_window(focus=False)

    def _stop_ask(self) -> None:
        session = self.ask_session
        self.machine.to(AppState.FINALIZING)
        self.background(
            lambda: run_stop_worker(
                self.pipeline,
                self.schedule,
                lambda result: self._question_ready(session, result),
                self._finalize_failed,
                "Question transcription",
            )
        )

    def _question_ready(self, session: AskSession | None, result: DictationResult) -> None:
        self.last_result = result
        question = result.text.strip()
        if session is None or session is not self.ask_session or self.ask is None:
            self.machine.to(AppState.IDLE)
            return
        if not question:
            self.ask_session = None
            self.machine.to(AppState.IDLE)
            self.view.notify_status("Could not understand the question", "info")
            return
        session.question = question
        session.audio_secs = result.audio_secs
        self.machine.to(AppState.THINKING)
        self.view.set_text(format_answer(question, ""))
        ask = self.ask
        self.background(
            lambda: run_ask_worker(
                ask=ask,
                session=session,
                session_info=self.session_info,
                pipeline=self.pipeline,
                history=self.history,
                schedule=self.schedule,
                on_progress=self._answer_progress,
                on_speaking=self._answer_speaking,
                on_answered=self._answered,
            )
        )

    def _answer_progress(self, session: AskSession, text: str) -> None:
        if session is self.ask_session and self.state in ANSWERING:
            self.view.set_text(format_answer(session.question, text))

    def _answer_speaking(self, session: AskSession) -> None:
        if session is self.ask_session and self.state is AppState.THINKING:
            self.machine.to(AppState.SPEAKING)

    def _answered(self, session: AskSession, result: AskResult) -> None:
        if session is not self.ask_session:
            return  # Cancelled or superseded session.
        self.ask_session = None
        self.last_answer = result
        if self.state in ANSWERING:
            self.machine.to(AppState.IDLE)
        if result.cancelled:
            return
        if result.answer:
            self.view.set_text(format_answer(session.question, result.answer))
        notice = answer_status(result)
        if notice is not None:
            self.view.notify_status(*notice)

    def _stop_answer(self) -> None:
        session = self.ask_session
        if session is not None:
            session.cancel.set()
        self.ask_session = None
        if self.state in ANSWERING:
            self.machine.to(AppState.IDLE)

    def _partial_from_worker(self, text: str) -> None:
        self.schedule(lambda: self.view.show_partial(text))

    def start_rewrite(self) -> bool:
        if self.llm is None or self.rewrite.running or self.state is not AppState.IDLE:
            return False
        original = self.view.get_text().strip()
        if not original:
            return False
        self.rewrite = RewriteState(original=original, running=True)
        self._rewrite_cancel = threading.Event()
        cancel = self._rewrite_cancel
        llm = self.llm
        self.view.notify_status("Rewriting...", "processing")
        self.background(
            lambda: run_rewrite_worker(
                llm=llm,
                original=original,
                max_tokens=self.rewrite_max_tokens,
                temperature=self.rewrite_temperature,
                cancel=cancel,
                schedule=self.schedule,
                on_progress=self._rewrite_progress,
                on_done=self._rewrite_done,
                on_failed=self._rewrite_failed,
            )
        )
        return True

    def _rewrite_current(self, cancel: threading.Event) -> bool:
        """False for stale callbacks: the rewrite was cancelled or replaced."""
        return cancel is self._rewrite_cancel and not cancel.is_set()

    def _rewrite_progress(self, text: str, cancel: threading.Event) -> None:
        if self._rewrite_current(cancel) and self.rewrite.running:
            self.rewrite.buffer = text
            self.view.set_text(text)

    def _rewrite_done(self, text: str, cancel: threading.Event) -> None:
        if not self._rewrite_current(cancel):
            self._rewrite_abandoned(cancel)
            return
        apply_rewrite_done(self.rewrite, self.view, text)

    def _rewrite_failed(self, message: str, cancel: threading.Event) -> None:
        if not self._rewrite_current(cancel):
            self._rewrite_abandoned(cancel)
            return
        apply_rewrite_failed(self.rewrite, self.view, message)

    def _rewrite_abandoned(self, cancel: threading.Event) -> None:
        """Rewrite cancelled (Esc, new dictation or question): end without touching the popup.

        Only restores the original if the popup still shows the partial rewrite. If newer text
        (dictation or answer) is already shown, it must not be overwritten by a stale callback.
        """
        if cancel is not self._rewrite_cancel:
            return  # A newer rewrite owns the state now.
        finalize_abandoned_rewrite(self.rewrite, self.view)

    def undo_rewrite(self) -> bool:
        if not self.rewrite.can_undo:
            return False
        self.view.set_text(self.rewrite.original)
        self.rewrite.can_undo = False
        self.view.set_rewrite_available(False)
        return True

    def shutdown(self) -> None:
        if self.ask_session is not None:
            self.ask_session.cancel.set()
        if self.state in RECORDING:
            try:
                self.pipeline.cancel()
            except Exception:
                log.exception("cancel during shutdown failed")
        self._rewrite_cancel.set()

    def status(self) -> dict[str, Any]:
        return {"state": self.state.value, "load_error": self.load_error}
