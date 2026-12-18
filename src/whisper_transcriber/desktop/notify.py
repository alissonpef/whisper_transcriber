"""Desktop notification fallbacks and delegation."""

from __future__ import annotations

import threading
from collections.abc import Callable

from whisper_transcriber.logging_setup import get_logger

log = get_logger(__name__)


class LogNotifier:
    """Notifier that only logs (no graphical backend)."""

    def notify(self, title: str, _body: str, /) -> bool:
        log.info("notification: %s", title)
        return False


class CallbackNotifier:
    """Delegated notifier (e.g., ``pystray`` balloon on Windows, attached when tray starts)."""

    def __init__(self) -> None:
        self._target: Callable[[str, str], None] | None = None
        self._lock = threading.Lock()

    def attach(self, target: Callable[[str, str], None] | None) -> None:
        with self._lock:
            self._target = target

    def notify(self, title: str, body: str) -> bool:
        with self._lock:
            target = self._target
        if target is None:
            log.info("notification (no tray): %s", title)
            return False
        try:
            target(title, body)
        except Exception:  # A desktop notification must not interrupt the application.
            log.debug("notification failed", exc_info=True)
            return False
        else:
            return True
