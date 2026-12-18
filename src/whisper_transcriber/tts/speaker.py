"""Streaming speech: sentences enter via :meth:`Speaker.say`, exit through the speaker (RF-20).

The ``llm-worker`` (calling ``say``) and ``tts-worker`` (thread here) run in parallel:
the 1st sentence starts playing while the LLM is still generating the next ones. A single
``player.play`` receives a generator that synthesizes sentence by sentence; ``cancel``
interrupts synthesis and playback (RF-21).
"""

from __future__ import annotations

import queue
import threading
import time
from collections.abc import Callable, Iterator

from whisper_transcriber.logging_setup import get_logger, redacted_exception
from whisper_transcriber.tts.base import AudioChunk, AudioPlayer, TextToSpeech
from whisper_transcriber.tts.sentences import clean_for_speech

log = get_logger(__name__)

_END = object()
_POLL_S = 0.02


class Speaker:
    def __init__(
        self,
        tts: TextToSpeech,
        player: AudioPlayer,
        cancel: threading.Event,
        *,
        on_first_audio: Callable[[], None] | None = None,
    ) -> None:
        self._tts = tts
        self._player = player
        self.cancel = cancel
        self._on_first_audio = on_first_audio
        self._queue: queue.Queue[object] = queue.Queue()
        self._thread: threading.Thread | None = None
        self.error: BaseException | None = None
        self.sentences_spoken = 0
        self.first_audio_at: float | None = None

    def start(self) -> Speaker:
        self._thread = threading.Thread(target=self._run, name="tts-worker", daemon=True)
        self._thread.start()
        return self

    def say(self, sentence: str) -> None:
        text = clean_for_speech(sentence)
        if text:
            self._queue.put(text)

    def finish(self) -> None:
        """No more sentences coming: the thread exits after speaking those in the queue."""
        self._queue.put(_END)

    def wait(self, timeout: float | None = None) -> bool:
        if self._thread is None:
            return True
        self._thread.join(timeout)
        return not self._thread.is_alive()

    def _sentences(self) -> Iterator[str]:
        while not self.cancel.is_set():
            try:
                item = self._queue.get(timeout=_POLL_S)
            except queue.Empty:
                continue
            if item is _END:
                return
            yield str(item)

    def _chunks(self) -> Iterator[AudioChunk]:
        for sentence in self._sentences():
            for chunk in self._tts.synthesize(sentence):
                if self.cancel.is_set():
                    return
                if self.first_audio_at is None:
                    self.first_audio_at = time.perf_counter()
                    if self._on_first_audio is not None:
                        self._on_first_audio()
                yield chunk
            self.sentences_spoken += 1

    def _run(self) -> None:
        try:
            self._player.play(self._chunks(), self.cancel)
        except Exception as exc:  # Keep speech worker failures inside this boundary.
            self.error = exc
            log.warning(
                "Speech worker failed (%s)", type(exc).__name__, exc_info=redacted_exception(exc)
            )
