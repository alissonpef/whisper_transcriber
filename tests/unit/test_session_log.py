"""T3.3: one structured ``event=session_end`` line per session, without content (A3.4)."""

from __future__ import annotations

import logging

import pytest

from tests.unit.test_app_state import (
    Clock,
    FakeInjector,
    FakePipeline,
    FakeView,
    Queue,
    press,
    settle,
)
from whisper_transcriber.app import AppController, AppServices
from whisper_transcriber.observability import format_event, nearest_rank

REQUIRED = (
    "os=",
    "mode=",
    "audio_s=",
    "segments=",
    "stt_ms_p95=",
    "total_ms=",
    "injector=",
    "hotkeys=",
    "fell_back=",
    "dropped_blocks=",
)


def test_format_event_is_key_value_and_normalizes_values() -> None:
    line = format_event("session_end", os="windows", note="two words=x", ok=True, secs=1.5)
    assert line == "event=session_end os=windows note=two_words_x ok=true secs=1.5"
    assert format_event("x", empty="") == "event=x empty=-"


def test_nearest_rank() -> None:
    assert nearest_rank([], 95) == 0
    assert nearest_rank([10], 95) == 10
    assert nearest_rank(list(range(1, 101)), 95) == 95
    assert nearest_rank([5, 1, 3], 50) == 3


def test_dictation_session_end_has_all_fields_and_no_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    transcript = "quantumzebra watermelon xpto9 littlesecret"
    ui, bg, clock = Queue(), Queue(), Clock()
    ctl = AppController(
        pipeline=FakePipeline(transcript),
        injector=FakeInjector(),
        view=FakeView(),
        schedule=ui,
        services=AppServices(
            background=bg, clock=clock, session_info={"os": "linux", "hotkeys": "pynput"}
        ),
    )
    ctl.load()
    settle(ui, bg)
    with caplog.at_level(logging.INFO):
        press(ctl, ui, clock)
        press(ctl, ui, clock)
        settle(ui, bg)
    lines = [r.getMessage() for r in caplog.records if "event=session_end" in r.getMessage()]
    assert len(lines) == 1
    line = lines[0]
    assert all(field in line for field in REQUIRED), line
    assert "os=linux" in line and "mode=dictate" in line and "hotkeys=pynput" in line
    assert "dropped_blocks=0" in line and "fell_back=false" in line
    assert not any(word in caplog.text for word in transcript.split())
