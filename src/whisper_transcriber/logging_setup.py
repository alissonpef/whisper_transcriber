"""Rotating logs without user content (RNF-13, RNF-14).

Dictated text, questions, answers, and clipboard contents are only logged when
``logging.log_text = true``; otherwise :func:`redact` logs only the length.
"""

from __future__ import annotations

import logging
import logging.handlers
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
MAX_BYTES = 1_000_000
BACKUP_COUNT = 3
ROOT_LOGGER = "whisper_transcriber"


@dataclass(slots=True)
class _LogPolicy:
    log_text: bool = False


_policy = _LogPolicy()


def redact(text: str) -> str:
    """User content for logging: raw text only with ``log_text=true``; else ``<N chars>``."""
    return text if _policy.log_text else f"<{len(text)} chars>"


def log_text_enabled() -> bool:
    return _policy.log_text


def migrate_legacy_log(legacy: Path, log_dir: Path) -> Path | None:
    """[L] Move v1 ``app.log`` (``~/.local/share/...``) into ``user_log_dir``."""
    target = log_dir / "app.legacy.log"
    if not legacy.is_file() or legacy.parent == log_dir:
        return None
    log_dir.mkdir(parents=True, exist_ok=True)
    try:
        shutil.move(str(legacy), str(target))
    except OSError:
        return None
    return target


def setup_logging(
    log_dir: Path,
    *,
    level: str = "INFO",
    log_text: bool = False,
    console: bool = True,
) -> logging.handlers.RotatingFileHandler:
    """Configure the root app logger. Idempotent (removes previous handlers)."""
    _policy.log_text = log_text
    log_dir.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger(ROOT_LOGGER)
    for handler in list(root.handlers):
        root.removeHandler(handler)
        handler.close()
    root.setLevel(level.upper())
    root.propagate = False

    formatter = logging.Formatter(LOG_FORMAT)
    file_handler = logging.handlers.RotatingFileHandler(
        log_dir / "app.log",
        maxBytes=MAX_BYTES,
        backupCount=BACKUP_COUNT,
        encoding="utf-8",  # Windows defaults may use another encoding.
    )
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)
    if console and sys.stderr is not None:  # The Windows GUI launcher may not provide stderr.
        stream = logging.StreamHandler()
        stream.setLevel(logging.WARNING)
        stream.setFormatter(formatter)
        root.addHandler(stream)
    return file_handler


def get_logger(name: str) -> logging.Logger:
    """Child logger of the root app logger (``whisper_transcriber.*``)."""
    if not name.startswith(ROOT_LOGGER):
        name = f"{ROOT_LOGGER}.{name}"
    return logging.getLogger(name)


def redacted_exception(error: BaseException) -> RuntimeError:
    """Keep exception messages and tracebacks from exposing user text in logs."""
    return RuntimeError(type(error).__name__)
