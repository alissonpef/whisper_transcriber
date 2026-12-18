"""Dictation pipeline: capture -> segmenter -> STT -> post-processing (T1.9, Section 5.3).

Threads per session:

- PortAudio callback -> ``capture_q`` (unbounded; ``put_nowait`` never blocks);
- ``segmenter``: consumes ``capture_q``, runs endpointing, and emits ``Segment`` to ``stt_q``;
- ``stt-worker``: transcribes in order, applies post-processing, and calls ``on_partial``.

``stop()`` follows rule 5.6-1: ``capture.stop(tail_grace_ms)`` delivers all blocks, the
``END`` sentinel becomes the final segment, and the worker drains the queue before
returning the final text.
"""

from __future__ import annotations

import queue
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from whisper_transcriber.audio.capture import AudioCapture
from whisper_transcriber.audio.endpointing import Endpointer, EndpointerSettings, SileroEndpointer
from whisper_transcriber.audio.segmenter import Segmenter, SegmenterSettings
from whisper_transcriber.config import Config
from whisper_transcriber.logging_setup import get_logger
from whisper_transcriber.observability import nearest_rank
from whisper_transcriber.stt.base import Segment, SpeechToText, SttRequest
from whisper_transcriber.stt.glossary import Glossary, GlossaryWatcher
from whisper_transcriber.stt.postprocess import PostProcessor, join_text

log = get_logger("pipelines.dictation")

_END = object()


def build_initial_prompt(style: str, previous_text: str, tail_words: int) -> str | None:
    """RF-07: style prompt + last ``tail_words`` words of the session."""
    tail = " ".join(previous_text.split()[-tail_words:]) if tail_words > 0 else ""
    prompt = " ".join(part for part in (style.strip(), tail) if part)
    return prompt or None


@dataclass(slots=True)
class DictationResult:
    session_id: str
    text: str
    raw_text: str
    segments: int
    segments_transcribed: int
    dropped: dict[str, int]
    audio_secs: float
    samples_captured: int
    samples_segmented: int
    dropped_blocks: int
    stt_ms: int
    finalize_ms: int  # stop() → texto final
    errors: int = 0
    cancelled: bool = False
    stt_ms_p95: int = 0  # Per-segment STT latency at the 95th percentile (T3.3).

    @property
    def samples_ok(self) -> bool:
        return self.samples_captured == self.samples_segmented


@dataclass(slots=True)
class _SessionState:
    text: str = ""
    raw_parts: list[str] = field(default_factory=list)
    segments: int = 0
    transcribed: int = 0
    dropped: dict[str, int] = field(default_factory=dict)
    stt_ms: int = 0
    segment_ms: list[int] = field(default_factory=list)
    errors: int = 0


EndpointerFactory = Callable[[], Endpointer]


@dataclass(slots=True)
class DictationHooks:
    glossary_watcher: GlossaryWatcher | None = None
    endpointer_factory: EndpointerFactory | None = None
    on_partial: Callable[[str], None] | None = None


class DictationPipeline:
    """One session at a time. ``start()`` -> (partials) -> ``stop()`` or ``cancel()``."""

    def __init__(
        self,
        cfg: Config,
        *,
        stt: SpeechToText,
        capture: AudioCapture,
        glossary: Glossary | None = None,
        hooks: DictationHooks | None = None,
    ) -> None:
        hooks = hooks or DictationHooks()
        self.cfg = cfg
        self.stt = stt
        self.capture = capture
        self.glossary_watcher = hooks.glossary_watcher
        if glossary is None and hooks.glossary_watcher is not None:
            hooks.glossary_watcher.refresh()
            glossary = hooks.glossary_watcher.glossary
        self.glossary = glossary or Glossary([])
        self._endpointer_factory = hooks.endpointer_factory or self._default_endpointer
        self._endpointer: Endpointer | None = None
        self.on_partial = hooks.on_partial
        self._post = PostProcessor(
            cfg.stt.hallucination_blocklist, self.glossary, style_prompt=cfg.stt.style_prompt
        )
        self._hotwords: str | None = None
        self._hotwords_ready = False
        self._lock = threading.Lock()
        self._session: _Session | None = None

    def _default_endpointer(self) -> Endpointer:
        a = self.cfg.audio
        return SileroEndpointer(
            settings=EndpointerSettings(
                sample_rate=a.sample_rate,
                endpoint_silence_ms=a.endpoint_silence_ms,
                min_speech_ms=a.min_speech_ms,
                vad_threshold=a.vad_threshold,
                energy_gate_dbfs=a.energy_gate_dbfs,
            ),
        )

    def prepare(self) -> None:
        """Load STT, VAD, and glossary token budget (``app.preload``)."""
        self.stt.load()
        self.hotwords()
        if self._endpointer is None:
            self._endpointer = self._endpointer_factory()

    def hotwords(self) -> str | None:
        if not self._hotwords_ready:
            budget = self.glossary.budget(self.cfg.stt.glossary_token_budget, self.stt.count_tokens)
            self._hotwords = budget.hotwords
            self._hotwords_ready = True
        return self._hotwords

    def set_glossary(self, glossary: Glossary) -> None:
        with self._lock:
            self.glossary = glossary
            self._post.glossary = glossary
            self._hotwords_ready = False

    @property
    def active(self) -> bool:
        return self._session is not None

    def start(self, session_id: str | None = None) -> str:
        # RF-15: reload glossary changes outside the lock used by set_glossary.
        watcher = self.glossary_watcher
        if watcher is not None and self._session is None and watcher.refresh():
            self.set_glossary(watcher.glossary)
        with self._lock:
            if self._session is not None:
                raise RuntimeError("a dictation session is already active")
            self.prepare()
            if not (self._endpointer is not None):
                raise RuntimeError("invalid runtime state: expected self._endpointer is not None")
            self._endpointer.reset()
            session = _Session(
                session_id or uuid.uuid4().hex[:12],
                pipeline=self,
                endpointer=self._endpointer,
                hotwords=self._hotwords,
            )
            self._session = session
        try:
            session.start()
        except Exception:
            # A failed microphone start must not leave a session active on the next attempt.
            with self._lock:
                if self._session is session:
                    self._session = None
            raise
        log.info("dictation started (session %s)", session.session_id)
        return session.session_id

    def stop(self, timeout_s: float | None = None) -> DictationResult:
        session = self._take_session()
        try:
            return session.stop(self.cfg.audio.tail_grace_ms, timeout_s)
        finally:
            log.info("dictation finished (session %s)", session.session_id)

    def cancel(self) -> None:
        session = self._session
        if session is None:
            return
        self._take_session()
        session.cancel()
        log.info("dictation cancelled (session %s)", session.session_id)

    def _take_session(self) -> _Session:
        with self._lock:
            session = self._session
            if session is None:
                raise RuntimeError("no active dictation session")
            self._session = None
            return session


class _Session:
    def __init__(
        self,
        session_id: str,
        *,
        pipeline: DictationPipeline,
        endpointer: Endpointer,
        hotwords: str | None,
    ) -> None:
        self.session_id = session_id
        self.p = pipeline
        self.hotwords = hotwords
        self.capture_q: queue.Queue[Any] = queue.Queue()  # ilimitada (RNF-05)
        self.stt_q: queue.Queue[tuple[Segment, bool]] = queue.Queue()
        self.state = _SessionState()
        self.done = threading.Event()
        self.cancelled = threading.Event()
        self.segmenter = Segmenter(
            session_id,
            endpointer=endpointer,
            on_segment=lambda seg, has_speech: self.stt_q.put((seg, has_speech)),
            settings=SegmenterSettings(
                sample_rate=pipeline.cfg.audio.sample_rate,
                max_segment_s=pipeline.cfg.audio.max_segment_s,
                energy_gate_dbfs=pipeline.cfg.audio.energy_gate_dbfs,
            ),
        )
        self._threads = [
            threading.Thread(target=self._segment_loop, name="segmenter", daemon=True),
            threading.Thread(target=self._stt_loop, name="stt-worker", daemon=True),
        ]

    def start(self) -> None:
        for thread in self._threads:
            thread.start()
        try:
            self.p.capture.start(self._on_block)
        except Exception:
            self.cancel()
            raise

    def _on_block(self, block: NDArray[np.float32]) -> None:
        self.capture_q.put_nowait(block)

    def _segment_loop(self) -> None:
        while True:
            item = self.capture_q.get()
            if item is _END:
                if not self.segmenter.finished:
                    self.segmenter.finish()
                return
            if self.cancelled.is_set():
                continue
            try:
                self.segmenter.feed(item)
            except Exception:
                log.exception("segmenter error")

    def _stt_loop(self) -> None:
        while True:
            segment, has_speech = self.stt_q.get()
            if not self.cancelled.is_set():
                self._transcribe(segment, has_speech)
            if segment.is_final:
                self.done.set()
                return

    def _transcribe(self, segment: Segment, has_speech: bool) -> None:
        state = self.state
        state.segments += 1
        if not has_speech or segment.audio.size == 0:
            state.dropped["no_vad_speech"] = state.dropped.get("no_vad_speech", 0) + 1
            return
        cfg = self.p.cfg.stt
        req = SttRequest(
            hotwords=self.hotwords,
            initial_prompt=build_initial_prompt(
                cfg.style_prompt, state.text, cfg.context_tail_words
            ),
            language=self.p.cfg.app.language,
        )
        try:
            transcript = self.p.stt.transcribe(segment.audio, req)
        except Exception as exc:  # Keep segment transcription failures inside this boundary.
            state.errors += 1
            log.exception("Segment transcription failed (%s)", type(exc).__name__, exc_info=False)
            return
        state.transcribed += 1
        state.stt_ms += transcript.elapsed_ms
        state.segment_ms.append(transcript.elapsed_ms)
        result = self.p._post.process(transcript, req, has_speech=has_speech)
        if result.dropped:
            state.dropped[result.dropped] = state.dropped.get(result.dropped, 0) + 1
            log.debug("segment %d dropped: %s", segment.index, result.dropped)
            return
        state.raw_parts.append(transcript.raw_text)
        state.text = join_text(state.text, result.text, keep_case=self.p.glossary.terms)
        log.debug(
            "segment %d (%s): %.2f s audio, %d ms STT",
            segment.index,
            segment.reason,
            transcript.audio_secs,
            transcript.elapsed_ms,
        )
        if not segment.is_final and self.p.on_partial is not None and not self.cancelled.is_set():
            try:
                self.p.on_partial(state.text)
            except Exception:
                log.exception("on_partial failed")

    def stop(self, tail_grace_ms: int, timeout_s: float | None) -> DictationResult:
        started = time.perf_counter()
        try:
            captured = self.p.capture.stop(tail_grace_ms)
        finally:
            self.capture_q.put(_END)
        if not self.done.wait(timeout_s):
            raise TimeoutError("STT did not finish in time")
        for thread in self._threads:
            thread.join(timeout=1.0)
        state = self.state
        return DictationResult(
            session_id=self.session_id,
            text=state.text,
            raw_text=" ".join(state.raw_parts),
            segments=state.segments,
            segments_transcribed=state.transcribed,
            dropped=dict(state.dropped),
            audio_secs=captured / self.p.cfg.audio.sample_rate,
            samples_captured=captured,
            samples_segmented=self.segmenter.samples_out,
            dropped_blocks=self.p.capture.dropped_blocks,
            stt_ms=state.stt_ms,
            finalize_ms=int((time.perf_counter() - started) * 1000),
            errors=state.errors,
            stt_ms_p95=nearest_rank(state.segment_ms, 95),
        )

    def cancel(self) -> None:
        self.cancelled.set()
        try:
            abort = getattr(self.p.capture, "abort", None)
            if abort is not None:
                abort()
            else:
                self.p.capture.stop(0)
        except Exception:
            log.exception("failed to abort capture")
        self.capture_q.put(_END)
