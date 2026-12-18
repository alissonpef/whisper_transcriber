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
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from typing import Any, Protocol

from whisper_transcriber.desktop.base import InjectResult, TextInjector
from whisper_transcriber.history.store import HistoryEntry, HistoryStore
from whisper_transcriber.llm.base import LLMClient
from whisper_transcriber.llm.prompts import rewrite_messages
from whisper_transcriber.logging_setup import get_logger, redacted_exception
from whisper_transcriber.observability import format_event
from whisper_transcriber.pipelines.ask import AskPipeline, AskResult
from whisper_transcriber.pipelines.dictation import DictationPipeline, DictationResult
from whisper_transcriber.state import BUSY, RECORDING, AppState, StateMachine

log = get_logger("app")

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

        def work() -> None:
            try:
                self.pipeline.prepare()
            except Exception as exc:  # Keep model startup failures inside this boundary.
                log.exception("Model startup failed (%s)", type(exc).__name__, exc_info=False)
                message = str(exc)  # `exc` deixa de existir ao sair do except
                self.schedule(lambda: self._loaded(message))
                return
            self.schedule(lambda: self._loaded(None))

        self.background(work)

    def _loaded(self, error: str | None) -> None:
        if error is not None:
            self.load_error = error
            self.machine.to(AppState.ERROR)
            self.view.notify_status(f"Error loading model: {error}", "error")
            return
        self.load_error = None
        self.machine.to(AppState.IDLE)
        if self.ask is not None:  # voz e LLM do Perguntar depois: o ditado já está pronto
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
            if not self.load_started:  # app.preload = false: carrega no 1º uso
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
        self.view.show_window(focus=False)  # RF-35: overlay sem roubar o foco

    def _stop_dictation(self) -> None:
        self.machine.to(AppState.FINALIZING)

        def work() -> None:
            try:
                result = self.pipeline.stop(timeout_s=60)
            except Exception as exc:  # Keep dictation finalization failures inside this boundary.
                log.exception(
                    "Dictation finalization failed (%s)", type(exc).__name__, exc_info=False
                )
                message = str(exc)
                self.schedule(lambda: self._finalize_failed(message))
                return
            self.schedule(lambda: self._finalized(result))

        self.background(work)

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
            self._log_dictation_end(result, "none")
            self.view.notify_status("Nothing was transcribed", "info")
            self.machine.to(AppState.IDLE)
            return
        self.view.append_final(text)
        self.rewrite.can_undo = False
        self.view.set_rewrite_available(False)

        def work() -> None:
            try:
                outcome = self.injector.inject(text)
            except Exception as exc:  # Keep text output failures inside this boundary.
                log.exception("Text output failed (%s)", type(exc).__name__, exc_info=False)
                outcome = InjectResult("none", False, type(exc).__name__)
            self.schedule(lambda: self._output_done(outcome))
            self._record_dictation(result)  # Persist after pasting to avoid delaying output.

        self.background(work)

    def _record_dictation(self, result: DictationResult) -> None:
        if self.history is None:
            return
        try:
            runtime = self.pipeline.stt.runtime
            self.history.add(
                HistoryEntry(
                    None,
                    "",
                    "dictation",
                    result.text,
                    raw_text=result.raw_text,
                    stt_model=runtime.model,
                    device=runtime.device,
                    audio_secs=round(result.audio_secs, 2),
                    latency_ms=result.finalize_ms,
                )
            )
        except Exception as exc:  # Keep dictation history write failures inside this boundary.
            log.warning(
                "Dictation history write failed (%s)",
                type(exc).__name__,
                exc_info=redacted_exception(exc),
            )

    def set_incognito(self, enabled: bool) -> None:
        """RF-26: subsequent sessions are not saved to history (does not persist across runs)."""
        if self.history is not None:
            self.history.incognito = enabled
        log.info("incognito mode %s", "on" if enabled else "off")

    def _output_done(self, outcome: InjectResult) -> None:
        self.last_inject = outcome
        if self.last_result is not None:
            self._log_dictation_end(self.last_result, outcome.method)
        if outcome.pasted:
            self.view.notify_status("✓ Text pasted", "success")
        elif outcome.method == "clipboard_only" or outcome.error:
            self.view.notify_status("✓ Copied to clipboard", "success")
        self.machine.to(AppState.IDLE)

    def _stt_fell_back(self) -> bool:
        runtime = getattr(getattr(self.pipeline, "stt", None), "runtime", None)
        return bool(getattr(runtime, "fell_back", False))

    def _log_dictation_end(self, result: DictationResult, injector: str) -> None:
        """One line per session (T3.3): counts and timings, never user text."""
        log.info(
            format_event(
                "session_end",
                os=self.session_info.get("os", "-"),
                mode="dictate",
                audio_s=round(result.audio_secs, 2),
                segments=result.segments,
                stt_ms_p95=result.stt_ms_p95,
                total_ms=result.finalize_ms,
                injector=injector,
                hotkeys=self.session_info.get("hotkeys", "-"),
                fell_back=self._stt_fell_back(),
                dropped_blocks=result.dropped_blocks,
            )
        )

    def _log_ask_end(self, session: AskSession, result: AskResult) -> None:
        log.info(
            format_event(
                "session_end",
                os=self.session_info.get("os", "-"),
                mode="ask",
                audio_s=round(session.audio_secs, 2),
                backend=result.backend or "-",
                clipboard=result.clipboard_used,
                cloud_blocked=result.cloud_blocked or "-",
                ttft_ms=result.first_token_ms if result.first_token_ms is not None else "-",
                first_audio_ms=result.first_audio_ms if result.first_audio_ms is not None else "-",
                total_ms=result.total_ms,
                cancelled=result.cancelled,
                error=bool(result.error),
                hotkeys=self.session_info.get("hotkeys", "-"),
                fell_back=self._stt_fell_back(),
            )
        )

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
        if state in ANSWERING:  # RF-21: o atalho Perguntar interrompe a resposta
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
        if not (self.ask is not None):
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
            # Read the current clipboard when the shortcut fires, outside the UI thread.
            session.clipboard_ready = threading.Event()
            clipboard = self.clipboard

            def read() -> None:
                try:
                    session.clipboard = clipboard.read() or None
                except (
                    Exception
                ) as exc:  # Keep clipboard lookup before a question failures inside this boundary.
                    log.warning(
                        "Clipboard lookup before a question failed (%s)",
                        type(exc).__name__,
                        exc_info=redacted_exception(exc),
                    )
                finally:
                    if not (session.clipboard_ready is not None):
                        raise RuntimeError(
                            "invalid runtime state: expected session.clipboard_ready is not None"
                        )
                    session.clipboard_ready.set()

            self.background(read)
        self.view.set_text("")
        self.machine.to(AppState.RECORDING_ASK)
        self.view.show_window(focus=False)

    def _stop_ask(self) -> None:
        session = self.ask_session
        self.machine.to(AppState.FINALIZING)

        def work() -> None:
            try:
                result = self.pipeline.stop(timeout_s=60)
            except Exception as exc:  # Keep question transcription failures inside this boundary.
                log.exception(
                    "Question transcription failed (%s)", type(exc).__name__, exc_info=False
                )
                message = str(exc)
                self.schedule(lambda: self._finalize_failed(message))
                return
            self.schedule(lambda: self._question_ready(session, result))

        self.background(work)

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

        def on_delta(text: str) -> None:
            self.schedule(lambda: self._answer_progress(session, text))

        def on_first_audio() -> None:
            self.schedule(lambda: self._answer_speaking(session))

        def work() -> None:
            if session.clipboard_ready is not None:
                session.clipboard_ready.wait(2.0)
            try:
                answer = ask.answer(
                    question,
                    clipboard=session.clipboard,
                    cancel=session.cancel,
                    on_delta=on_delta,
                    on_first_audio=on_first_audio,
                )
            except Exception as exc:  # Keep question generation failures inside this boundary.
                log.exception("Question generation failed (%s)", type(exc).__name__, exc_info=False)
                answer = AskResult(
                    question=question,
                    error=f"unexpected failure ({type(exc).__name__})",
                    cancelled=session.cancel.is_set(),
                )
            self._log_ask_end(session, answer)
            self.schedule(lambda: self._answered(session, answer))
            self._record_answer(session, answer)

        self.background(work)

    def _answer_progress(self, session: AskSession, text: str) -> None:
        if session is self.ask_session and self.state in ANSWERING:
            self.view.set_text(format_answer(session.question, text))

    def _answer_speaking(self, session: AskSession) -> None:
        if session is self.ask_session and self.state is AppState.THINKING:
            self.machine.to(AppState.SPEAKING)

    def _answered(self, session: AskSession, result: AskResult) -> None:
        if session is not self.ask_session:
            return  # sessão cancelada ou substituída
        self.ask_session = None
        self.last_answer = result
        if self.state in ANSWERING:
            self.machine.to(AppState.IDLE)
        if result.cancelled:
            return
        if result.answer:
            self.view.set_text(format_answer(session.question, result.answer))
        if result.error:
            self.view.notify_status(f"No answer: {result.error}", "error")
        elif result.tts_error:
            self.view.notify_status("Voice unavailable; text-only answer", "error")
        elif result.cloud_blocked == "secret":
            self.view.notify_status("Possible secret detected: answered locally", "info")

    def _stop_answer(self) -> None:
        session = self.ask_session
        if session is not None:
            session.cancel.set()
        self.ask_session = None
        if self.state in ANSWERING:
            self.machine.to(AppState.IDLE)

    def _record_answer(self, session: AskSession, result: AskResult) -> None:
        if self.history is None or result.cancelled or not result.answer:
            return
        try:
            runtime = self.pipeline.stt.runtime
            self.history.add(
                HistoryEntry(
                    None,
                    "",
                    "question",
                    session.question,
                    answer=result.answer,
                    context_excerpt=result.context,
                    backend=result.backend,
                    stt_model=runtime.model,
                    device=runtime.device,
                    audio_secs=round(session.audio_secs, 2),
                    latency_ms=result.first_audio_ms or result.first_token_ms,
                )
            )
        except Exception as exc:  # Keep question history write failures inside this boundary.
            log.warning(
                "Question history write failed (%s)",
                type(exc).__name__,
                exc_info=redacted_exception(exc),
            )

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

        def work() -> None:
            parts: list[str] = []
            try:
                for chunk in llm.stream(
                    rewrite_messages(original),
                    max_tokens=self.rewrite_max_tokens,
                    temperature=self.rewrite_temperature,
                    cancel=cancel,
                ):
                    parts.append(chunk)
                    snapshot = "".join(parts)
                    self.schedule(partial(self._rewrite_progress, snapshot, cancel))
            except Exception as exc:  # Keep rewrite generation failures inside this boundary.
                log.exception("Rewrite generation failed (%s)", type(exc).__name__, exc_info=False)
                message = str(exc)
                self.schedule(lambda: self._rewrite_failed(message, cancel))
                return
            final = "".join(parts).strip()
            if cancel.is_set():
                self.schedule(lambda: self._rewrite_failed("cancelled", cancel))
            elif not final:
                self.schedule(lambda: self._rewrite_failed("empty response", cancel))
            else:
                self.schedule(lambda: self._rewrite_done(final, cancel))

        self.background(work)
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
        self.rewrite.buffer = text
        self.rewrite.running = False
        self.rewrite.can_undo = True
        self.view.set_text(text)
        self.view.set_rewrite_available(True)
        self.view.notify_status("✓ Rewritten (Undo available)", "success")

    def _rewrite_failed(self, message: str, cancel: threading.Event) -> None:
        if not self._rewrite_current(cancel):
            self._rewrite_abandoned(cancel)
            return
        original = self.rewrite.original
        self.rewrite.running = False
        self.rewrite.can_undo = False
        self.view.set_text(original)  # o original nunca se perde
        self.view.set_rewrite_available(False)
        self.view.notify_status(f"Rewrite failed: {message}", "error")

    def _rewrite_abandoned(self, cancel: threading.Event) -> None:
        """Rewrite cancelled (Esc, new dictation or question): end without touching the popup.

        Only restores the original if the popup still shows the partial rewrite. If newer text
        (dictation or answer) is already shown, it must not be overwritten by a stale callback.
        """
        if cancel is not self._rewrite_cancel:
            return  # há uma reescrita mais nova: o estado é dela
        shown = self.view.get_text().strip()
        if self.rewrite.running and shown and shown == self.rewrite.buffer.strip():
            self.view.set_text(self.rewrite.original)
        self.rewrite.running = False
        self.rewrite.can_undo = False
        self.view.set_rewrite_available(False)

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
