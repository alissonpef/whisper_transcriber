"""Deterministic fakes for tests (no mic, GPU, network, or models).

Exposed as fixtures in ``tests/conftest.py``.
"""

from __future__ import annotations

import queue
import subprocess
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np
from numpy.typing import NDArray

from whisper_transcriber.llm.base import ChatMessage
from whisper_transcriber.stt.base import RuntimeInfo, SttRequest, Transcript
from whisper_transcriber.tts.base import AudioChunk

SAMPLE_RATE = 16_000

# --------------------------------------------------------------------------- áudio


class FakeInputStream:
    """Mimics ``sounddevice.InputStream`` with documented PortAudio semantics.

    ``stop()`` delivers pending buffers before returning; ``abort()`` discards them.
    With ``autoplay=False``, blocks are only delivered via :meth:`emit` (synchronous).
    """

    def __init__(self, owner: FakeSoundDevice, **kwargs: Any) -> None:
        self.owner = owner
        self.kwargs = kwargs
        self.samplerate: int = int(kwargs.get("samplerate", SAMPLE_RATE))
        self.blocksize: int = int(kwargs.get("blocksize", 512))
        self.callback: Callable[..., None] = kwargs["callback"]
        self.active = False
        self.closed = False
        self.delivered_samples = 0
        self._lock = threading.Lock()
        self._stop_flag = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self.owner.streams.append(self)
        self.active = True
        if self.owner.autoplay:
            self._thread = threading.Thread(target=self._run, daemon=True, name="fake-portaudio")
            self._thread.start()

    def _run(self) -> None:
        period = self.blocksize / self.samplerate
        next_t = time.perf_counter()
        while not self._stop_flag.is_set():
            self._deliver_next()
            if self.owner.realtime:
                next_t += period
                delay = next_t - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
            else:
                time.sleep(0.0002)

    def _deliver_next(self) -> None:
        with self._lock:
            block = self.owner.next_block(self.blocksize)
            self.delivered_samples += len(block)
            self.callback(block.reshape(-1, 1).copy(), len(block), None, self.owner.status)

    def emit(self, n_blocks: int = 1) -> None:
        for _ in range(n_blocks):
            self._deliver_next()

    def _halt_thread(self) -> None:
        self._stop_flag.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def stop(self) -> None:
        self._halt_thread()
        for _ in range(self.owner.pending_on_stop):
            self._deliver_next()
        self.active = False

    def abort(self) -> None:
        self._halt_thread()
        self.active = False

    def close(self) -> None:
        self._halt_thread()
        self.active = False
        self.closed = True


class FakeOutputStream:
    """Mimics ``sounddevice.OutputStream``: records what was written (int16)."""

    def __init__(self, owner: FakeSoundDevice, **kwargs: Any) -> None:
        self.owner = owner
        self.kwargs = kwargs
        self.samplerate = int(kwargs.get("samplerate", 22_050))
        self.written: list[NDArray[np.int16]] = []
        self.active = False
        self.closed = False
        self.aborted = False

    def start(self) -> None:
        self.active = True
        self.owner.output_streams.append(self)

    def write(self, data: NDArray[np.int16]) -> bool:
        if self.owner.realtime_output:
            time.sleep(len(data) / self.samplerate)
        self.written.append(np.asarray(data).copy())
        self.owner.first_write_at = self.owner.first_write_at or time.perf_counter()
        return False

    def stop(self) -> None:
        self.active = False

    def abort(self) -> None:
        self.aborted = True
        self.active = False

    def close(self) -> None:
        self.active = False
        self.closed = True


class FakeSoundDevice:
    """Replacement for the ``sounddevice`` module (only the subset used by the app)."""

    class PortAudioError(Exception):
        pass

    def __init__(
        self,
        audio: NDArray[np.float32] | None = None,
        *,
        autoplay: bool = False,
        realtime: bool = False,
        pending_on_stop: int = 2,
        realtime_output: bool = False,
    ) -> None:
        self.audio = np.zeros(0, dtype=np.float32) if audio is None else audio.astype(np.float32)
        self.autoplay = autoplay
        self.realtime = realtime
        self.realtime_output = realtime_output
        self.pending_on_stop = pending_on_stop
        self.status: Any = None
        self.cursor = 0
        self.exhausted = threading.Event()
        self.streams: list[FakeInputStream] = []
        self.output_streams: list[FakeOutputStream] = []
        self.first_write_at: float | None = None
        self.default = type("Default", (), {"device": (0, 1), "hostapi": 0})()

    def next_block(self, size: int) -> NDArray[np.float32]:
        block = self.audio[self.cursor : self.cursor + size]
        self.cursor += len(block)
        if len(block) < size:
            self.exhausted.set()
            block = np.concatenate([block, np.zeros(size - len(block), dtype=np.float32)])
        return block

    def InputStream(self, **kwargs: Any) -> FakeInputStream:
        return FakeInputStream(self, **kwargs)

    def OutputStream(self, **kwargs: Any) -> FakeOutputStream:
        return FakeOutputStream(self, **kwargs)

    def query_devices(self, device: Any = None, kind: str | None = None) -> Any:
        devices = [
            {
                "name": "Fake Mic",
                "index": 0,
                "hostapi": 0,
                "max_input_channels": 1,
                "max_output_channels": 0,
                "default_samplerate": 48_000.0,
            },
            {
                "name": "Fake Speaker",
                "index": 1,
                "hostapi": 0,
                "max_input_channels": 0,
                "max_output_channels": 2,
                "default_samplerate": 48_000.0,
            },
        ]
        if kind == "input":
            return devices[0]
        if kind == "output":
            return devices[1]
        if device is not None:
            return devices[int(device)]
        return devices

    def query_hostapis(self, index: int | None = None) -> Any:
        apis = [{"name": "Fake API", "devices": [0, 1], "default_input_device": 0}]
        return apis[index] if index is not None else apis


# --------------------------------------------------------------------------- STT


WORD_FREQS: dict[str, float] = {
    "faz": 300.0,
    "o": 380.0,
    "merge": 460.0,
    "da": 540.0,
    "branch": 620.0,
    "e": 700.0,
    "roda": 780.0,
    "pytest": 860.0,
    "no": 940.0,
    "container": 1020.0,
    "kubernetes": 1100.0,
    "deploy": 1180.0,
}


WORD_GAP_MS = 120
TONE_AMPLITUDE = 0.3


def tone_words_audio(
    words: Sequence[str],
    *,
    word_ms: int = 300,
    lead_ms: int = 0,
    tail_ms: int = 0,
) -> NDArray[np.float32]:
    """Generates audio where each word is a pure tone (decodable by :class:`ToneWordSTT`)."""
    parts: list[NDArray[np.float32]] = [np.zeros(SAMPLE_RATE * lead_ms // 1000, np.float32)]
    for i, word in enumerate(words):
        n = SAMPLE_RATE * word_ms // 1000
        t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
        parts.append((TONE_AMPLITUDE * np.sin(2 * np.pi * WORD_FREQS[word] * t)).astype(np.float32))
        if i < len(words) - 1:
            parts.append(np.zeros(SAMPLE_RATE * WORD_GAP_MS // 1000, np.float32))
    parts.append(np.zeros(SAMPLE_RATE * tail_ms // 1000, np.float32))
    return np.concatenate(parts)


class FakeSTT:
    """Scripted STT: returns texts in sequence or from a ``(audio, req) -> str`` function."""

    def __init__(
        self,
        texts: Sequence[str] | Callable[[NDArray[np.float32], SttRequest], str] | None = None,
        *,
        model: str = "fake",
        device: str = "cpu",
        delay_s: float = 0.0,
    ) -> None:
        self._texts = texts
        self._index = 0
        self._runtime = RuntimeInfo(model=model, device=device, compute_type="int8")  # type: ignore[arg-type]
        self.delay_s = delay_s
        self.loaded = False
        self.calls: list[tuple[int, SttRequest]] = []
        self.audio_seen: list[NDArray[np.float32]] = []

    def load(self) -> RuntimeInfo:
        self.loaded = True
        return self._runtime

    @property
    def runtime(self) -> RuntimeInfo:
        return self._runtime

    def _next_text(self, audio: NDArray[np.float32], req: SttRequest) -> str:
        if callable(self._texts):
            return self._texts(audio, req)
        if not self._texts:
            return ""
        text = self._texts[min(self._index, len(self._texts) - 1)]
        self._index += 1
        return text

    def transcribe(self, audio: NDArray[np.float32], req: SttRequest) -> Transcript:
        self.calls.append((len(audio), req))
        self.audio_seen.append(audio)
        if self.delay_s:
            time.sleep(self.delay_s)
        text = self._next_text(audio, req)
        return Transcript(
            text=text,
            raw_text=text,
            audio_secs=len(audio) / SAMPLE_RATE,
            elapsed_ms=int(self.delay_s * 1000),
            no_speech=not text,
        )

    def count_tokens(self, text: str) -> int:
        return len(text.replace(",", " ").split())


class ToneWordSTT(FakeSTT):
    """Decodes audio from :func:`tone_words_audio` back into words (via FFT)."""

    def __init__(self, *, min_ms: int = 150, **kwargs: Any) -> None:
        super().__init__(self._decode, **kwargs)
        self.min_samples = SAMPLE_RATE * min_ms // 1000

    def _decode(self, audio: NDArray[np.float32], _req: SttRequest) -> str:
        voiced = np.abs(audio) > 0.02
        words: list[str] = []
        start: int | None = None
        silent = 0
        for i, flag in enumerate(np.append(voiced, [False] * 400)):
            if flag:
                start = i if start is None else start
                silent = 0
            elif start is not None:
                silent += 1
                if silent >= 400:  # 25 ms sem amostras altas fecha a palavra
                    end = i - silent + 1
                    if end - start >= self.min_samples:
                        words.append(self._word_of(audio[start:end]))
                    start, silent = None, 0
        return " ".join(words)

    @staticmethod
    def _word_of(chunk: NDArray[np.float32]) -> str:
        spectrum = np.abs(np.fft.rfft(chunk))
        peak = float(np.fft.rfftfreq(len(chunk), 1 / SAMPLE_RATE)[int(np.argmax(spectrum))])
        return min(WORD_FREQS, key=lambda word: abs(WORD_FREQS[word] - peak))


# --------------------------------------------------------------------------- LLM / TTS


class FakeLLM:
    """Scripted LLMClient; respects ``cancel`` between tokens."""

    def __init__(
        self,
        tokens: Sequence[str] = ("Test ", "response."),
        *,
        name: str = "local",
        is_cloud: bool = False,
        available: bool = True,
        **options: Any,
    ) -> None:
        unknown = set(options) - {"delay_s", "error", "error_after"}
        if unknown:
            raise TypeError(f"Unexpected FakeLLM options: {', '.join(sorted(unknown))}")
        self.tokens = list(tokens)
        self.name = name
        self.is_cloud = is_cloud
        self._available = available
        self.delay_s = float(options.get("delay_s", 0.0))
        self.error: Exception | None = options.get("error")
        self.error_after = int(options.get("error_after", 0))
        self.calls: list[list[ChatMessage]] = []
        self.kwargs: list[dict[str, Any]] = []
        self.finished = threading.Event()

    def available(self) -> bool:
        return self._available

    def stream(
        self,
        messages: Sequence[ChatMessage],
        *,
        max_tokens: int,
        temperature: float,
        cancel: threading.Event,
    ) -> Iterator[str]:
        self.calls.append(list(messages))
        self.kwargs.append({"max_tokens": max_tokens, "temperature": temperature})
        for i, token in enumerate(self.tokens):
            if self.error is not None and i >= self.error_after:
                raise self.error
            if cancel.is_set():
                return
            if self.delay_s:
                time.sleep(self.delay_s)
            yield token
        if self.error is not None and self.error_after >= len(self.tokens):
            raise self.error
        self.finished.set()


class FakeTTS:
    """TextToSpeech that returns silence and records when each sentence was requested."""

    def __init__(self, *, sample_rate: int = 22_050, samples_per_sentence: int = 2205) -> None:
        self.sample_rate = sample_rate
        self.samples_per_sentence = samples_per_sentence
        self.loaded = False
        self.sentences: list[tuple[str, float]] = []

    def load(self) -> None:
        self.loaded = True

    def synthesize(self, sentence: str) -> Iterator[AudioChunk]:
        self.sentences.append((sentence, time.perf_counter()))
        yield AudioChunk(np.zeros(self.samples_per_sentence, np.int16), self.sample_rate)


# --------------------------------------------------------------------------- desktop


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
        self, audio: NDArray[np.float32], **kwargs: Any
    ) -> tuple[Iterator[FakeWhisperSegment], dict[str, Any]]:
        self.calls.append(kwargs)
        n = len(self.calls)
        should_fail = self.device in self.fail_on and (
            self.fail_at == "warmup" or (self.fail_at == "runtime" and n >= 2)
        )

        def gen() -> Iterator[FakeWhisperSegment]:
            if should_fail:  # como no CTranslate2: o erro aparece ao consumir o gerador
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
