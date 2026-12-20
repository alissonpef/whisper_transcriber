"""Ask mode: pipeline and controller (RF-16..RF-22)."""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from tests.fakes import FakeClipboard, FakeLLM, FakeSoundDevice, FakeTTS
from tests.unit.test_app_state import (
    Clock,
    FakeInjector,
    FakePipeline,
    FakeView,
    Queue,
    _Runtime,
    settle,
)
from whisper_transcriber.app import AppController, AppServices
from whisper_transcriber.audio.playback import SoundDevicePlayer
from whisper_transcriber.history.store import SQLiteHistoryStore
from whisper_transcriber.llm.router import LLMRouter, RouterPolicy
from whisper_transcriber.pipelines.ask import AskOptions, AskPipeline, truncate_clipboard
from whisper_transcriber.state import AppState

S = AppState
ANSWER = ["A pod ", "is the smallest unit ", "in Kubernetes. ", "It groups ", "containers."]


def make_ask(
    *,
    llm: FakeLLM | None = None,
    cloud: FakeLLM | None = None,
    tts: FakeTTS | None = None,
    sd: FakeSoundDevice | None = None,
    **options: Any,
) -> AskPipeline:
    use_clipboard = str(options.pop("use_clipboard", "hotkey"))
    speak = bool(options.pop("speak", True))
    router = LLMRouter(
        mode="auto",
        local=llm if llm is not None else FakeLLM(ANSWER),
        cloud=cloud,
        policy=RouterPolicy(**options),
    )
    return AskPipeline(
        router=router,
        tts=tts if tts is not None else FakeTTS(),
        player=SoundDevicePlayer(sd_module=sd or FakeSoundDevice()),
        options=AskOptions(use_clipboard=use_clipboard, speak=speak),
    )


def test_clipboard_included_only_when_enabled() -> None:
    hotkey = make_ask(use_clipboard="hotkey")
    assert hotkey.include_clipboard(with_clipboard=True)
    assert not hotkey.include_clipboard(with_clipboard=False)
    always = make_ask(use_clipboard="always")
    assert always.include_clipboard(True) and always.include_clipboard(False)
    never = make_ask(use_clipboard="never")
    assert not never.include_clipboard(True) and not never.include_clipboard(False)

    # de ponta a ponta no controller: o que chega ao LLM
    for use_clipboard, action, expected in (
        ("hotkey", "ask", False),
        ("hotkey", "ask-clipboard", True),
        ("never", "ask-clipboard", False),
        ("always", "ask", True),
    ):
        llm = FakeLLM(["Answer."])
        ctl, ui, bg, clock = make_controller(make_ask(llm=llm, use_clipboard=use_clipboard))
        ctl.clipboard = FakeClipboard("Traceback: KeyError 'x'")
        ask_cycle(ctl, ui, bg, clock, action)
        prompt = llm.calls[0][1].content
        assert ("<clipboard>" in prompt) is expected, (use_clipboard, action)
        assert ("KeyError" in prompt) is expected


def test_cancel_stops_llm_and_tts() -> None:
    sd = FakeSoundDevice(realtime_output=True)
    tts = FakeTTS(samples_per_sentence=22_050 * 2)  # 2 s de fala por frase
    llm = FakeLLM(["Sentence one. "] + ["word "] * 200, delay_s=0.02)  # ~4 s gerando
    ask = make_ask(llm=llm, tts=tts, sd=sd)
    cancel = threading.Event()
    spoke = threading.Event()
    box: dict[str, Any] = {}

    worker = threading.Thread(
        target=lambda: box.update(
            result=ask.answer("explain", clipboard=None, cancel=cancel, on_first_audio=spoke.set)
        )
    )
    worker.start()
    assert spoke.wait(10)  # SPEAKING: speech started while the LLM keeps generating.
    time.sleep(0.1)
    started = time.perf_counter()
    cancel.set()
    worker.join(1)
    elapsed_ms = (time.perf_counter() - started) * 1000

    assert not worker.is_alive()
    assert elapsed_ms <= 200, elapsed_ms  # RF-21
    result = box["result"]
    assert result.cancelled and not llm.finished.is_set()  # o LLM parou no meio
    assert len(llm.calls) == 1
    stream = sd.output_streams[0]
    assert stream.aborted and stream.closed
    assert sum(len(w) for w in stream.written) < 22_050 * 2  # a 1ª frase nem terminou


def test_answer_streams_text_and_speech() -> None:
    tts = FakeTTS()
    ask = make_ask(tts=tts)
    deltas: list[str] = []
    result = ask.answer(
        "what is a pod?", clipboard=None, cancel=threading.Event(), on_delta=deltas.append
    )
    assert result.answer == "".join(ANSWER).strip()
    assert result.backend == "local" and not result.cancelled and result.error is None
    assert deltas[-1].strip() == result.answer and len(deltas) == len(ANSWER)
    assert [s for s, _ in tts.sentences] == [
        "A pod is the smallest unit in Kubernetes.",
        "It groups containers.",
    ]
    assert result.first_token_ms is not None and result.first_audio_ms is not None


def test_no_speech_when_disabled_or_voice_missing() -> None:
    tts = FakeTTS()
    result = make_ask(tts=tts, speak=False).answer("hi", clipboard=None, cancel=threading.Event())
    assert result.answer and tts.sentences == [] and result.first_audio_ms is None
    no_voice = AskPipeline(router=make_ask().router, tts=None, player=None)
    assert not no_voice.can_speak
    assert no_voice.answer("hi", clipboard=None, cancel=threading.Event()).answer


def test_llm_failure_is_reported() -> None:
    router = LLMRouter(mode="local", local=None, cloud=None)
    result = AskPipeline(router=router, tts=FakeTTS(), player=None).answer(
        "hi", clipboard=None, cancel=threading.Event()
    )
    assert result.error and "Local LLM unavailable" in result.error and result.answer == ""


def test_truncate_clipboard_keeps_head_and_tail() -> None:
    text = "CMD python app.py\n" + "log line\n" * 1000 + "KeyError: 'token'"
    out = truncate_clipboard(text, 300)
    assert len(out) <= 300
    assert out.startswith("CMD python app.py") and out.endswith("KeyError: 'token'")
    assert "[…]" in out
    assert truncate_clipboard("  short  ", 300) == "short"
    assert truncate_clipboard("abc", 0) == ""


def make_controller(ask: AskPipeline | None, **kw: Any):  # type: ignore[no-untyped-def]
    ui, bg, clock = Queue(), Queue(), Clock()
    ctl = AppController(
        pipeline=FakePipeline(kw.pop("text", "what is a pod?")),
        injector=FakeInjector(),
        view=FakeView(),
        schedule=ui,
        services=AppServices(background=bg, clock=clock, ask=ask, **kw),
    )
    ctl.load()
    settle(ui, bg)
    return ctl, ui, bg, clock


def press(ctl: AppController, ui: Queue, clock: Clock, action: str) -> None:
    clock.advance()
    ctl.trigger(action)
    ui.run_all()


def ask_cycle(ctl: AppController, ui: Queue, bg: Queue, clock: Clock, action: str = "ask") -> None:
    press(ctl, ui, clock, action)
    assert ctl.state is S.RECORDING_ASK
    press(ctl, ui, clock, action)
    assert ctl.state is S.FINALIZING
    settle(ui, bg)


@pytest.mark.parametrize("action", ["dictate", "ask", "ask-clipboard"])
@pytest.mark.parametrize("from_shortcut", [False, True])
def test_popup_record_mode_and_stop(action: str, from_shortcut: bool) -> None:
    llm = FakeLLM(["Answer."])
    ctl, ui, bg, _clock = make_controller(
        make_ask(llm=llm), clipboard=FakeClipboard("Copied context")
    )
    if from_shortcut:
        ctl.trigger(action)
        ui.run_all()
    else:
        ctl.toggle_from_popup(action)

    expected_state = S.RECORDING_DICTATE if action == "dictate" else S.RECORDING_ASK
    assert ctl.state is expected_state
    ctl.toggle_from_popup("dictate" if from_shortcut else action)
    assert ctl.state is S.FINALIZING
    settle(ui, bg)

    assert ctl.state is S.IDLE and ctl.pipeline.calls == ["prepare", "start", "stop"]
    if action == "dictate":
        assert ctl.injector.injected == ["what is a pod?"] and llm.calls == []
    else:
        assert ctl.injector.injected == [] and ctl.last_answer is not None
        assert ("Copied context" in llm.calls[0][1].content) is (action == "ask-clipboard")


def test_ask_cycle_states_text_and_history(tmp_path: Path) -> None:

    history = SQLiteHistoryStore(tmp_path / "h.sqlite3")
    ctl, ui, bg, clock = make_controller(make_ask(), history=history)
    ctl.pipeline.stt = type("Stt", (), {"runtime": _Runtime()})()
    ask_cycle(ctl, ui, bg, clock)

    assert ctl.state is S.IDLE
    assert ctl.view.states[-5:] == [S.RECORDING_ASK, S.FINALIZING, S.THINKING, S.SPEAKING, S.IDLE]
    assert ctl.view.text == "Q: what is a pod?\n\nA: " + "".join(ANSWER).strip()
    assert ctl.injector.injected == []  # Answer is not pasted.
    entry = history.last()
    assert entry is not None and entry.kind == "question"
    assert entry.text == "what is a pod?" and entry.answer == "".join(ANSWER).strip()
    assert entry.backend == "local" and entry.context_excerpt is None
    assert (entry.stt_model, entry.device, entry.audio_secs) == ("small", "cuda", 1.0)
    history.close()


def test_ask_session_end_log_has_no_content(caplog: pytest.LogCaptureFixture) -> None:
    ctl, ui, bg, clock = make_controller(make_ask())
    with caplog.at_level(logging.INFO):
        ask_cycle(ctl, ui, bg, clock)
    lines = [r.getMessage() for r in caplog.records if "event=session_end" in r.getMessage()]
    assert len(lines) == 1 and "mode=ask" in lines[0] and "backend=local" in lines[0]
    assert "clipboard=false" in lines[0] and "cancelled=false" in lines[0]
    assert "pod" not in lines[0] and "".join(ANSWER).split()[0] not in lines[0]


def test_raw_llm_exception_becomes_error_and_ui_returns_to_idle() -> None:
    """Regression: raw ValueError/RuntimeError from llama.cpp must not hang in THINKING."""
    llm = FakeLLM(["x"], error=RuntimeError("CUDA OOM"))
    ctl, ui, bg, clock = make_controller(make_ask(llm=llm))
    ask_cycle(ctl, ui, bg, clock)
    assert ctl.state is S.IDLE and ctl.ask_session is None
    assert ctl.last_answer is not None and "RuntimeError" in (ctl.last_answer.error or "")
    assert any(kind == "error" for kind, _ in ctl.view.status)


def test_ask_worker_exception_never_leaves_ui_stuck() -> None:
    class Boom:
        def answer(self, *args: Any, **kwargs: Any) -> Any:
            raise ValueError("Requested tokens exceed context window")

        def prepare(self) -> None:
            pass

        def include_clipboard(self, with_clipboard: bool) -> bool:
            return False

    ctl, ui, bg, clock = make_controller(Boom())  # type: ignore[arg-type]
    ask_cycle(ctl, ui, bg, clock)
    assert ctl.state is S.IDLE and ctl.ask_session is None
    assert any(kind == "error" and "ValueError" in msg for kind, msg in ctl.view.status)


@pytest.mark.parametrize("from_popup", [False, True])
def test_ask_trigger_during_answer_cancels(from_popup: bool) -> None:
    ctl, ui, bg, clock = make_controller(make_ask())
    press(ctl, ui, clock, "ask")
    press(ctl, ui, clock, "ask")
    bg.run_all()  # transcreveu
    ui.run_all()
    assert ctl.state is S.THINKING
    session = ctl.ask_session
    assert session is not None

    if from_popup:
        ctl.toggle_from_popup("dictate")
    else:
        press(ctl, ui, clock, "ask")
    assert ctl.state is S.IDLE and session.cancel.is_set()
    settle(ui, bg)  # Worker finishes later; stale result is ignored.
    assert ctl.state is S.IDLE and ctl.last_answer is None
    assert ("info", "Answer interrupted") in ctl.view.status


def test_dictate_during_answer_cancels_and_starts_dictation() -> None:
    ctl, ui, bg, clock = make_controller(make_ask())
    press(ctl, ui, clock, "ask")
    press(ctl, ui, clock, "ask")
    bg.run_all()
    ui.run_all()
    session = ctl.ask_session
    assert ctl.state is S.THINKING and session is not None
    press(ctl, ui, clock, "dictate")
    assert session.cancel.is_set() and ctl.state is S.RECORDING_DICTATE


def test_escape_cancels_answer_and_recording() -> None:
    ctl, ui, _bg, clock = make_controller(make_ask())
    press(ctl, ui, clock, "ask")
    press(ctl, ui, clock, "cancel")
    assert ctl.state is S.IDLE and ctl.pipeline.calls[-1] == "cancel"
    assert ctl.ask_session is None


def test_ask_unavailable_without_llm() -> None:
    ctl, ui, _bg, clock = make_controller(None)
    press(ctl, ui, clock, "ask")
    assert ctl.state is S.IDLE
    assert any("Ask unavailable" in text for _k, text in ctl.view.status)


def test_empty_question_returns_to_idle() -> None:
    ctl, ui, bg, clock = make_controller(make_ask(), text="")
    ask_cycle(ctl, ui, bg, clock)
    assert ctl.state is S.IDLE
    assert ("info", "Could not understand the question") in ctl.view.status


def test_secret_in_clipboard_is_answered_locally_and_reported() -> None:
    cloud = FakeLLM(["cloud."], name="gemini", is_cloud=True)
    ask = make_ask(cloud=cloud, use_clipboard="hotkey", cloud_clipboard="always")
    ctl, ui, bg, clock = make_controller(ask)
    ctl.clipboard = FakeClipboard("export AWS_KEY=" + "AKIA" + "".join("ABCDEFGHIJKLMNOP"))
    ask_cycle(ctl, ui, bg, clock, "ask-clipboard")
    assert cloud.calls == []
    assert ctl.last_answer is not None and ctl.last_answer.backend == "local"
    assert ctl.last_answer.cloud_blocked == "secret"
    assert any("secret" in text for _k, text in ctl.view.status)


def test_clipboard_read_failure_does_not_block() -> None:
    class BrokenClipboard:
        def read(self) -> str:
            raise OSError("clipboard busy")

    llm = FakeLLM(["Ok."])
    ctl, ui, bg, clock = make_controller(make_ask(llm=llm, use_clipboard="always"))
    ctl.clipboard = BrokenClipboard()
    ask_cycle(ctl, ui, bg, clock)
    assert ctl.state is S.IDLE and "<clipboard>" not in llm.calls[0][1].content
