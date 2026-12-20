"""End-to-end Ask pipeline with real threads and fake mic, STT, LLM, and TTS (RF-16..RF-21)."""

from __future__ import annotations

import queue
import threading
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from tests.fakes import FakeClipboard, FakeLLM, FakeSoundDevice, FakeSTT, FakeTTS
from tests.unit.test_app_state import FakeInjector, FakeView
from whisper_transcriber.app import DEBOUNCE_S, AppController, AppServices
from whisper_transcriber.audio.capture import SoundDeviceCapture
from whisper_transcriber.audio.playback import SoundDevicePlayer
from whisper_transcriber.bench.audio import read_wav
from whisper_transcriber.config import Config
from whisper_transcriber.history.store import SQLiteHistoryStore
from whisper_transcriber.llm.router import LLMRouter
from whisper_transcriber.pipelines.ask import AskPipeline
from whisper_transcriber.pipelines.dictation import DictationPipeline
from whisper_transcriber.state import AppState

S = AppState
SR = 16_000
CI_TINY = Path(__file__).resolve().parents[1] / "fixtures" / "audio" / "ci_tiny"


class UiLoop:
    """A real "UI thread": executes tasks in order on a single thread."""

    def __init__(self) -> None:
        self._queue: queue.SimpleQueue[Callable[[], None]] = queue.SimpleQueue()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._stop = threading.Event()
        self._thread.start()

    def __call__(self, task: Callable[[], None]) -> None:
        self._queue.put(task)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self._queue.get(timeout=0.01)()
            except queue.Empty:
                continue

    def close(self) -> None:
        self._stop.set()
        self._thread.join(1)


def wait_until(predicate: Callable[[], bool], timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("timed out")
        time.sleep(0.005)


def _assert_question_output(ctl: AppController, view: FakeView, llm: FakeLLM) -> None:
    answer = "It is a key error. The key does not exist in the dictionary."
    result = ctl.last_answer
    assert result is not None and result.answer == answer and result.backend == "local"
    assert result.clipboard_used and result.context == "KeyError: 'token'"
    assert view.text == f"Q: What does this error mean\n\nA: {answer}"
    assert S.THINKING in view.states and S.SPEAKING in view.states
    assert view.states[-1] is S.IDLE
    prompt = llm.calls[0][1].content
    assert "<clipboard>\nKeyError: 'token'\n</clipboard>" in prompt
    assert prompt.endswith("Question: What does this error mean")


def _assert_speech_and_history(
    tts: FakeTTS, speaker_out: FakeSoundDevice, history: SQLiteHistoryStore
) -> None:
    assert [s for s, _ in tts.sentences] == [
        "It is a key error.",
        "The key does not exist in the dictionary.",
    ]
    stream = speaker_out.output_streams[0]
    assert stream.closed and not stream.aborted
    assert sum(len(w) for w in stream.written) == 2 * 2205
    wait_until(lambda: history.count() == 1)
    entry = history.last()
    answer = "It is a key error. The key does not exist in the dictionary."
    assert entry is not None and entry.kind == "question" and entry.answer == answer
    assert entry.context_excerpt == "KeyError: 'token'" and entry.backend == "local"
    assert (entry.stt_model, entry.device) == ("small", "cuda")


def _build_ask_harness(
    tmp_path: Path,
) -> tuple[
    AppController,
    FakeView,
    UiLoop,
    SQLiteHistoryStore,
    FakeSoundDevice,
    FakeSoundDevice,
    FakeLLM,
    FakeTTS,
]:
    question_audio = np.concatenate(
        [
            np.zeros(SR // 4, np.float32),
            read_wav(CI_TINY / "ci001.wav"),
            np.zeros(SR // 4, np.float32),
        ]
    )
    mic = FakeSoundDevice(question_audio, autoplay=True, realtime=False, pending_on_stop=2)
    speaker_out = FakeSoundDevice(realtime_output=True)
    stt = FakeSTT(["what does this error mean"], model="small", device="cuda")
    llm = FakeLLM(
        ["It is a ", "key error. ", "The key ", "does not exist ", "in the dictionary."],
        delay_s=0.05,
    )
    tts = FakeTTS()
    pipeline = DictationPipeline(Config(), stt=stt, capture=SoundDeviceCapture(sd_module=mic))
    ask = AskPipeline(
        router=LLMRouter(mode="auto", local=llm, cloud=None),
        tts=tts,
        player=SoundDevicePlayer(sd_module=speaker_out),
    )
    history = SQLiteHistoryStore(tmp_path / "history.sqlite3")
    view = FakeView()
    ui = UiLoop()
    ctl = AppController(
        pipeline=pipeline,
        injector=FakeInjector(),
        view=view,
        schedule=ui,
        services=AppServices(
            ask=ask, history=history, clipboard=FakeClipboard("KeyError: 'token'")
        ),
    )
    return ctl, view, ui, history, mic, speaker_out, llm, tts


def test_question_wav_to_spoken_answer_with_fakes(tmp_path: Path) -> None:
    ctl, view, ui, history, mic, speaker_out, llm, tts = _build_ask_harness(tmp_path)
    try:
        ctl.load()
        wait_until(lambda: ctl.state is S.IDLE)

        ctl.trigger("ask-clipboard")
        wait_until(lambda: ctl.state is S.RECORDING_ASK)
        wait_until(mic.exhausted.is_set)
        time.sleep(DEBOUNCE_S + 0.05)
        ctl.trigger("ask-clipboard")  # The same shortcut stops recording.
        wait_until(lambda: ctl.state is S.SPEAKING)
        assert not llm.finished.is_set()  # Speech begins before generation finishes (RF-20).
        wait_until(lambda: ctl.state is S.IDLE and ctl.last_answer is not None)

        _assert_question_output(ctl, view, llm)
        _assert_speech_and_history(tts, speaker_out, history)
    finally:
        ctl.shutdown()
        ui.close()
        history.close()
