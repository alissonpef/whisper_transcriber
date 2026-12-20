"""Session logging and persistence helpers for :mod:`whisper_transcriber.app`."""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping
from functools import partial
from typing import Any

from whisper_transcriber.app_types import AskSession, ClipboardReader, RewriteState, Task
from whisper_transcriber.desktop.base import InjectResult, TextInjector
from whisper_transcriber.history.store import HistoryEntry, HistoryStore
from whisper_transcriber.llm.base import LLMClient
from whisper_transcriber.llm.prompts import rewrite_messages
from whisper_transcriber.logging_setup import get_logger, redacted_exception
from whisper_transcriber.observability import format_event
from whisper_transcriber.pipelines.ask import AskPipeline, AskResult
from whisper_transcriber.pipelines.dictation import DictationResult

log = get_logger("app")


def stt_fell_back(pipeline: Any) -> bool:
    runtime = getattr(getattr(pipeline, "stt", None), "runtime", None)
    return bool(getattr(runtime, "fell_back", False))


def log_dictation_end(
    session_info: Mapping[str, str], pipeline: Any, result: DictationResult, injector: str
) -> None:
    """One line per session (T3.3): counts and timings, never user text."""
    log.info(
        format_event(
            "session_end",
            os=session_info.get("os", "-"),
            mode="dictate",
            audio_s=round(result.audio_secs, 2),
            segments=result.segments,
            stt_ms_p95=result.stt_ms_p95,
            total_ms=result.finalize_ms,
            injector=injector,
            hotkeys=session_info.get("hotkeys", "-"),
            fell_back=stt_fell_back(pipeline),
            dropped_blocks=result.dropped_blocks,
        )
    )


def log_ask_end(
    session_info: Mapping[str, str], pipeline: Any, session: AskSession, result: AskResult
) -> None:
    log.info(
        format_event(
            "session_end",
            os=session_info.get("os", "-"),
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
            hotkeys=session_info.get("hotkeys", "-"),
            fell_back=stt_fell_back(pipeline),
        )
    )


def record_dictation(history: HistoryStore | None, pipeline: Any, result: DictationResult) -> None:
    if history is None:
        return
    try:
        runtime = pipeline.stt.runtime
        history.add(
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


def record_answer(
    history: HistoryStore | None, pipeline: Any, session: AskSession, result: AskResult
) -> None:
    if history is None or result.cancelled or not result.answer:
        return
    try:
        runtime = pipeline.stt.runtime
        history.add(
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


def read_clipboard_async(
    background: Callable[[Task], None], session: AskSession, clipboard: ClipboardReader
) -> None:
    """Read the current clipboard when the shortcut fires, outside the UI thread."""
    ready = threading.Event()
    session.clipboard_ready = ready

    def read() -> None:
        try:
            session.clipboard = clipboard.read() or None
        except Exception as exc:  # Keep clipboard lookup failures inside this boundary.
            log.warning(
                "Clipboard lookup before a question failed (%s)",
                type(exc).__name__,
                exc_info=redacted_exception(exc),
            )
        finally:
            ready.set()

    background(read)


def run_ask_worker(  # noqa: PLR0913 (explicit callbacks avoid coupling to AppController)
    *,
    ask: AskPipeline,
    session: AskSession,
    session_info: Mapping[str, str],
    pipeline: Any,
    history: HistoryStore | None,
    schedule: Callable[[Task], None],
    on_progress: Callable[[AskSession, str], None],
    on_speaking: Callable[[AskSession], None],
    on_answered: Callable[[AskSession, AskResult], None],
) -> None:
    if session.clipboard_ready is not None:
        session.clipboard_ready.wait(2.0)
    try:
        answer = ask.answer(
            session.question,
            clipboard=session.clipboard,
            cancel=session.cancel,
            on_delta=lambda text: schedule(lambda: on_progress(session, text)),
            on_first_audio=lambda: schedule(lambda: on_speaking(session)),
        )
    except Exception as exc:  # Keep question generation failures inside this boundary.
        log.exception("Question generation failed (%s)", type(exc).__name__, exc_info=False)
        answer = AskResult(
            question=session.question,
            error=f"unexpected failure ({type(exc).__name__})",
            cancelled=session.cancel.is_set(),
        )
    log_ask_end(session_info, pipeline, session, answer)
    schedule(lambda: on_answered(session, answer))
    record_answer(history, pipeline, session, answer)


def run_output_worker(  # noqa: PLR0913 (explicit callbacks avoid coupling to AppController)
    *,
    injector: TextInjector,
    text: str,
    result: DictationResult,
    history: HistoryStore | None,
    pipeline: Any,
    schedule: Callable[[Task], None],
    on_done: Callable[[InjectResult], None],
) -> None:
    try:
        outcome = injector.inject(text)
    except Exception as exc:  # Keep text output failures inside this boundary.
        log.exception("Text output failed (%s)", type(exc).__name__, exc_info=False)
        outcome = InjectResult("none", False, type(exc).__name__)
    schedule(lambda: on_done(outcome))
    record_dictation(history, pipeline, result)


def answer_status(result: AskResult) -> tuple[str, str] | None:
    if result.error:
        return (f"No answer: {result.error}", "error")
    if result.tts_error:
        return ("Voice unavailable; text-only answer", "error")
    if result.cloud_blocked == "secret":
        return ("Possible secret detected: answered locally", "info")
    return None


def run_load_worker(
    pipeline: Any, schedule: Callable[[Task], None], on_loaded: Callable[[str | None], None]
) -> None:
    try:
        pipeline.prepare()
    except Exception as exc:  # Keep model startup failures inside this boundary.
        log.exception("Model startup failed (%s)", type(exc).__name__, exc_info=False)
        message = str(exc)  # `exc` is cleared when leaving the except block.
        schedule(lambda: on_loaded(message))
        return
    schedule(lambda: on_loaded(None))


def run_stop_worker(
    pipeline: Any,
    schedule: Callable[[Task], None],
    on_result: Callable[[DictationResult], None],
    on_error: Callable[[str], None],
    label: str,
) -> None:
    try:
        result = pipeline.stop(timeout_s=60)
    except Exception as exc:  # Keep pipeline stop failures inside this boundary.
        log.exception("%s failed (%s)", label, type(exc).__name__, exc_info=False)
        message = str(exc)
        schedule(lambda: on_error(message))
        return
    schedule(lambda: on_result(result))


def apply_rewrite_done(rewrite: RewriteState, view: Any, text: str) -> None:
    rewrite.buffer = text
    rewrite.running = False
    rewrite.can_undo = True
    view.set_text(text)
    view.set_rewrite_available(True)
    view.notify_status("✓ Rewritten (Undo available)", "success")


def apply_rewrite_failed(rewrite: RewriteState, view: Any, message: str) -> None:
    original = rewrite.original
    rewrite.running = False
    rewrite.can_undo = False
    view.set_text(original)  # Never lose the original text.
    view.set_rewrite_available(False)
    view.notify_status(f"Rewrite failed: {message}", "error")


def finalize_abandoned_rewrite(rewrite: RewriteState, view: Any) -> None:
    shown = view.get_text().strip()
    if rewrite.running and shown and shown == rewrite.buffer.strip():
        view.set_text(rewrite.original)
    rewrite.running = False
    rewrite.can_undo = False
    view.set_rewrite_available(False)


def run_rewrite_worker(  # noqa: PLR0913 (explicit callbacks avoid coupling to AppController)
    *,
    llm: LLMClient,
    original: str,
    max_tokens: int,
    temperature: float,
    cancel: threading.Event,
    schedule: Callable[[Task], None],
    on_progress: Callable[[str, threading.Event], None],
    on_done: Callable[[str, threading.Event], None],
    on_failed: Callable[[str, threading.Event], None],
) -> None:
    parts: list[str] = []
    try:
        for chunk in llm.stream(
            rewrite_messages(original),
            max_tokens=max_tokens,
            temperature=temperature,
            cancel=cancel,
        ):
            parts.append(chunk)
            snapshot = "".join(parts)
            schedule(partial(on_progress, snapshot, cancel))
    except Exception as exc:  # Keep rewrite generation failures inside this boundary.
        log.exception("Rewrite generation failed (%s)", type(exc).__name__, exc_info=False)
        message = str(exc)
        schedule(lambda: on_failed(message, cancel))
        return
    final = "".join(parts).strip()
    if cancel.is_set():
        schedule(lambda: on_failed("cancelled", cancel))
    elif not final:
        schedule(lambda: on_failed("empty response", cancel))
    else:
        schedule(lambda: on_done(final, cancel))
