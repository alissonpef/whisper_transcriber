"""Rotating logs without user content (RNF-13, RNF-14, T1.2)."""

from __future__ import annotations

import logging
import logging.handlers
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from tests.fakes import FakeSoundDevice, FakeSTT, tone_words_audio
from whisper_transcriber import logging_setup
from whisper_transcriber.audio.capture import SoundDeviceCapture
from whisper_transcriber.audio.endpointing import energy_endpointer
from whisper_transcriber.config import Config
from whisper_transcriber.logging_setup import (
    BACKUP_COUNT,
    MAX_BYTES,
    get_logger,
    migrate_legacy_log,
    redact,
    setup_logging,
)
from whisper_transcriber.pipelines.dictation import DictationHooks, DictationPipeline

PRIVATE_TRANSCRIPT = "Database password hunter2 on Kubernetes"


@pytest.fixture
def log_dir(tmp_path: Path) -> Iterator[Path]:
    path = tmp_path / "logs"
    yield path
    root = logging.getLogger(logging_setup.ROOT_LOGGER)
    for handler in list(root.handlers):
        root.removeHandler(handler)
        handler.close()
    logging_setup._policy.log_text = False


def read_log(log_dir: Path) -> str:
    for handler in logging.getLogger(logging_setup.ROOT_LOGGER).handlers:
        handler.flush()
    return (log_dir / "app.log").read_text(encoding="utf-8")


def test_transcript_text_not_logged_by_default(log_dir: Path) -> None:
    setup_logging(log_dir, level="DEBUG", console=False)  # Worst case: DEBUG level.
    sd = FakeSoundDevice(tone_words_audio(["roda", "pytest"], tail_ms=900), autoplay=True)
    stt = FakeSTT([PRIVATE_TRANSCRIPT, "Thanks for watching."])
    pipeline = DictationPipeline(
        Config(),
        stt=stt,
        capture=SoundDeviceCapture(sd_module=sd),
        hooks=DictationHooks(endpointer_factory=energy_endpointer),
    )
    pipeline.start()
    deadline = time.monotonic() + 10
    while not sd.exhausted.is_set() and time.monotonic() < deadline:
        time.sleep(0.005)
    result = pipeline.stop(timeout_s=10)
    assert result.text == PRIVATE_TRANSCRIPT

    content = read_log(log_dir)
    assert "dictation started" in content and "dictation finished" in content
    for word in ("hunter2", "Database", "Thanks for watching"):
        assert word not in content  # ...but never written to the log.
    get_logger("test").info("transcription: %s", redact(PRIVATE_TRANSCRIPT))
    assert f"<{len(PRIVATE_TRANSCRIPT)} chars>" in read_log(log_dir)
    assert "hunter2" not in read_log(log_dir)


def test_log_text_opt_in_for_debugging(log_dir: Path) -> None:
    setup_logging(log_dir, log_text=True, console=False)
    assert logging_setup.log_text_enabled()
    get_logger("test").info("text: %s", redact(PRIVATE_TRANSCRIPT))
    assert PRIVATE_TRANSCRIPT in read_log(log_dir)


def test_rotation_configured(log_dir: Path) -> None:
    handler = setup_logging(log_dir, console=False)
    assert isinstance(handler, logging.handlers.RotatingFileHandler)
    assert (MAX_BYTES, BACKUP_COUNT) == (1_000_000, 3)
    assert handler.maxBytes == MAX_BYTES and handler.backupCount == BACKUP_COUNT
    assert handler.encoding == "utf-8"
    assert Path(handler.baseFilename) == log_dir / "app.log"
    root = logging.getLogger(logging_setup.ROOT_LOGGER)
    assert root.propagate is False

    handler.maxBytes = 2_000  # Real rotation without writing 1 MB.
    log = get_logger("rotation")
    for i in range(200):
        log.info("line %03d with accents: action, memory", i)
    files = sorted(p.name for p in log_dir.iterdir())
    assert files == ["app.log", "app.log.1", "app.log.2", "app.log.3"]


def test_setup_is_idempotent(log_dir: Path) -> None:
    setup_logging(log_dir, console=False)
    setup_logging(log_dir, console=True)
    root = logging.getLogger(logging_setup.ROOT_LOGGER)
    files = [h for h in root.handlers if isinstance(h, logging.handlers.RotatingFileHandler)]
    assert len(files) == 1
    streams = [h for h in root.handlers if type(h) is logging.StreamHandler]
    assert len(streams) == 1 and streams[0].level == logging.WARNING


def test_get_logger_prefix() -> None:
    assert get_logger("stt.x").name == "whisper_transcriber.stt.x"
    assert get_logger("whisper_transcriber.app").name == "whisper_transcriber.app"


def test_migrate_legacy_log(tmp_path: Path) -> None:
    legacy = tmp_path / "share" / "app.log"
    legacy.parent.mkdir()
    legacy.write_text("legacy log", encoding="utf-8")
    target = migrate_legacy_log(legacy, tmp_path / "state" / "log")
    assert target == tmp_path / "state" / "log" / "app.legacy.log"
    assert target.read_text(encoding="utf-8") == "legacy log"
    assert not legacy.exists()
    assert migrate_legacy_log(legacy, tmp_path / "state" / "log") is None  # Nothing to migrate.
