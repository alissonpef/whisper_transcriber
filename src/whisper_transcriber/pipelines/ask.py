"""Ask mode: transcribed question -> LLM (routed) -> text + voice (RF-16..RF-22).

Recording and transcribing the question use the same :class:`DictationPipeline` as
dictation (lossless capture, glossary). This module handles what comes next:

- decides whether the clipboard is included (``ask.use_clipboard``: never | always |
  hotkey) and truncates it to ``ask.clipboard_max_chars`` (keeping start and end, where
  a log's command and error typically live);
- builds the prompt (``ASK_PROMPT``), calls :class:`LLMRouter`, and forwards deltas to
  the UI and :class:`Speaker` (the first sentence speaks before the LLM finishes);
- ``cancel`` stops LLM and TTS together (RF-21).

Question and answer text is never written to the log.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from whisper_transcriber.llm.base import BackendName, LLMError
from whisper_transcriber.llm.prompts import ask_messages
from whisper_transcriber.llm.router import LLMRouter, StreamParameters
from whisper_transcriber.logging_setup import get_logger, redacted_exception
from whisper_transcriber.tts.base import AudioPlayer, TextToSpeech
from whisper_transcriber.tts.sentences import SentenceSplitter
from whisper_transcriber.tts.speaker import Speaker

log = get_logger(__name__)

TRUNCATION_MARK = "\n[…]\n"
SPEECH_WAIT_S = 600.0  # teto de segurança; cancel encerra em ≤ 200 ms


def truncate_clipboard(text: str, max_chars: int) -> str:
    """Keep the start and end (command and final error of a log) within ``max_chars``."""
    text = text.strip()
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    keep = max_chars - len(TRUNCATION_MARK)
    if keep <= 0:
        return text[-max_chars:]
    head = keep // 3
    return text[:head] + TRUNCATION_MARK + text[len(text) - (keep - head) :]


@dataclass(slots=True)
class AskResult:
    question: str
    answer: str = ""
    backend: BackendName | None = None
    clipboard_used: bool = False
    context: str | None = None
    cloud_blocked: str | None = None
    cancelled: bool = False
    error: str | None = None
    tts_error: str | None = None
    first_token_ms: int | None = None
    first_audio_ms: int | None = None
    total_ms: int = 0


@dataclass(slots=True)
class _AnswerOutput:
    result: AskResult
    speaker: Speaker | None
    on_delta: Callable[[str], None] | None
    splitter: SentenceSplitter = field(default_factory=SentenceSplitter)
    parts: list[str] = field(default_factory=list)

    def receive(self, delta: str, elapsed_ms: Callable[[], int]) -> None:
        if self.result.first_token_ms is None:
            self.result.first_token_ms = elapsed_ms()
        self.parts.append(delta)
        if self.on_delta is not None:
            self.on_delta("".join(self.parts))
        if self.speaker is not None:
            for sentence in self.splitter.feed(delta):
                self.speaker.say(sentence)

    def finish(self, *, cancelled: bool) -> None:
        speaker = self.speaker
        if speaker is None:
            return
        if not cancelled:
            for sentence in self.splitter.flush():
                speaker.say(sentence)
        speaker.finish()
        speaker.wait(SPEECH_WAIT_S)
        if speaker.error is not None:
            self.result.tts_error = f"{type(speaker.error).__name__}: {speaker.error}"


@dataclass(frozen=True, slots=True)
class AskOptions:
    use_clipboard: str = "hotkey"
    clipboard_max_chars: int = 6000
    max_tokens: int = 300
    temperature: float = 0.3
    speak: bool = True


class AskPipeline:
    def __init__(
        self,
        *,
        router: LLMRouter,
        tts: TextToSpeech | None = None,
        player: AudioPlayer | None = None,
        options: AskOptions | None = None,
    ) -> None:
        options = options or AskOptions()
        self.router = router
        self.tts = tts
        self.player = player
        self.use_clipboard = options.use_clipboard
        self.clipboard_max_chars = options.clipboard_max_chars
        self.max_tokens = options.max_tokens
        self.temperature = options.temperature
        self.speak = options.speak

    @property
    def can_speak(self) -> bool:
        return self.speak and self.tts is not None and self.player is not None

    def include_clipboard(self, with_clipboard: bool) -> bool:
        """RF-17: ``always`` always; ``hotkey`` only via the Ask+clipboard hotkey."""
        if self.use_clipboard == "always":
            return True
        return self.use_clipboard == "hotkey" and with_clipboard

    def prepare(self) -> None:
        """Preload local LLM and voice (RF-27, R11: no cold start). Failure is non-fatal."""
        local = self.router.local
        load_llm = getattr(local, "load", None)
        if self.router.mode != "gemini" and callable(load_llm) and self.router.has_local():
            try:
                load_llm()
            except Exception as exc:  # Keep question pipeline warmup failures inside this boundary.
                log.warning(
                    "Question pipeline warmup failed (%s)",
                    type(exc).__name__,
                    exc_info=redacted_exception(exc),
                )
        if self.can_speak and self.tts is not None:
            try:
                self.tts.load()
            except Exception as exc:  # Keep question pipeline warmup failures inside this boundary.
                log.warning(
                    "Question pipeline warmup failed (%s)",
                    type(exc).__name__,
                    exc_info=redacted_exception(exc),
                )

    def answer(
        self,
        question: str,
        *,
        clipboard: str | None,
        cancel: threading.Event,
        on_delta: Callable[[str], None] | None = None,
        on_first_audio: Callable[[], None] | None = None,
    ) -> AskResult:
        started = time.perf_counter()
        context = truncate_clipboard(clipboard, self.clipboard_max_chars) if clipboard else ""
        result = AskResult(question=question, clipboard_used=bool(context), context=context or None)

        def elapsed_ms() -> int:
            return int((time.perf_counter() - started) * 1000)

        def first_audio() -> None:
            result.first_audio_ms = elapsed_ms()
            if on_first_audio is not None:
                on_first_audio()

        speaker = self._start_speaker(cancel, first_audio)
        output = _AnswerOutput(result, speaker, on_delta)
        try:
            self._stream_reply(output, cancel, elapsed_ms)
        finally:
            output.finish(cancelled=cancel.is_set())
        result.answer = "".join(output.parts).strip()
        result.cancelled = cancel.is_set()
        result.total_ms = elapsed_ms()
        self._log_result(result)
        return result

    def _stream_reply(
        self,
        output: _AnswerOutput,
        cancel: threading.Event,
        elapsed_ms: Callable[[], int],
    ) -> None:
        result = output.result
        try:
            routed = self.router.stream(
                ask_messages(result.question, result.context),
                question=result.question,
                clipboard=result.context,
                parameters=StreamParameters(self.max_tokens, self.temperature, cancel),
            )
            result.cloud_blocked = routed.cloud_blocked
            for delta in routed:
                if cancel.is_set():
                    break
                output.receive(delta, elapsed_ms)
            result.backend = routed.backend
        except LLMError as exc:
            result.error = str(exc)
            log.warning("Ask: LLM failed (%s)", type(exc).__name__)
        except Exception as exc:
            # Native LLM errors must return the UI to idle without logging question content.
            result.error = f"unexpected LLM error ({type(exc).__name__})"
            log.exception("Backend generation failed (%s)", type(exc).__name__, exc_info=False)

    def _start_speaker(
        self, cancel: threading.Event, on_first_audio: Callable[[], None]
    ) -> Speaker | None:
        if not self.speak or self.tts is None or self.player is None:
            return None
        return Speaker(self.tts, self.player, cancel, on_first_audio=on_first_audio).start()

    @staticmethod
    def _log_result(result: AskResult) -> None:
        log.info(
            "Ask: backend=%s first_token=%s ms first_audio=%s ms total=%d ms "
            "clipboard=%s cancelled=%s",
            result.backend or "-",
            result.first_token_ms,
            result.first_audio_ms,
            result.total_ms,
            result.clipboard_used,
            result.cancelled,
        )
