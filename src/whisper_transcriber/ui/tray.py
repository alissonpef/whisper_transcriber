"""System tray icon (``pystray``) for Linux and Windows (RF-25, RF-26, RF-28, RF-41).

On macOS the tray is disabled: ``pystray.Icon.run()`` requires the main thread, which is
owned by Tk (RF-41). ``pystray``/Pillow are imported lazily in :meth:`TrayIcon.start`.

Callbacks run on the ``pystray`` thread; the caller (the runtime) dispatches them
to the UI thread.
"""

from __future__ import annotations

import contextlib
import importlib
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PIL import Image

from whisper_transcriber.logging_setup import get_logger, redacted_exception

logger = get_logger("ui.tray")


def tray_supported(os_name: str) -> bool:
    """RF-41: no tray on macOS (Tk already owns the main thread)."""
    return os_name in ("linux", "windows")


def _import_pystray() -> tuple[Any, Any] | None:
    try:
        importlib.import_module("pystray")
        pystray = sys.modules["pystray"]
    except Exception as exc:  # Keep system tray dependency probe failures inside this boundary.
        logger.info(
            "System tray dependency probe failed (%s)",
            type(exc).__name__,
            exc_info=redacted_exception(exc),
        )
        return None
    return pystray, Image


class TrayIcon:
    def __init__(
        self,
        on_toggle: Callable[[], None],
        on_quit: Callable[[], None],
        *,
        on_history: Callable[[], None] | None = None,
        on_incognito: Callable[[bool], None] | None = None,
    ) -> None:
        self._on_toggle = on_toggle
        self._on_quit = on_quit
        self._on_history = on_history
        self._on_incognito = on_incognito
        self.incognito = False
        self._icon: Any = None
        self._thread: threading.Thread | None = None

    @property
    def running(self) -> bool:
        return self._icon is not None

    def build_menu_items(self, pystray: Any) -> list[Any]:
        items = [pystray.MenuItem("Show / Hide", self._handle_toggle, default=True)]
        if self._on_history is not None:
            items.append(pystray.MenuItem("History", self._handle_history))
        if self._on_incognito is not None:
            items.append(
                pystray.MenuItem(
                    "Incognito (do not save history)",
                    self._handle_incognito,
                    checked=lambda _item: self.incognito,
                )
            )
        items += [pystray.Menu.SEPARATOR, pystray.MenuItem("Quit", self._handle_quit)]
        return items

    def start(self, icon_path: str | Path) -> None:
        modules = _import_pystray()
        if modules is None:
            return
        pystray, image_module = modules
        path = Path(icon_path)
        if not path.exists():
            logger.warning("tray icon not found: %s", path)
            return
        try:
            image = image_module.open(str(path))
        except Exception:
            logger.exception("failed to open tray icon")
            return

        self._icon = pystray.Icon(
            name="whisper-transcriber",
            icon=image,
            title="Whisper Transcriber",
            menu=pystray.Menu(*self.build_menu_items(pystray)),
        )
        self._thread = threading.Thread(target=self._icon.run, daemon=True, name="tray-icon")
        self._thread.start()
        logger.info("tray started")

    def notify(self, title: str, body: str) -> None:
        """[W] balloon/toast via ``Shell_NotifyIcon`` (RF-28)."""
        icon = self._icon
        if icon is None or not getattr(icon, "HAS_NOTIFICATION", False):
            raise RuntimeError("tray notifications are not supported")
        icon.notify(body, title)

    def stop(self) -> None:
        if self._icon is not None:
            with contextlib.suppress(Exception):
                self._icon.stop()
            self._icon = None
        logger.debug("tray stopped")

    def _safe(self, name: str, fn: Callable[[], None]) -> None:
        try:
            fn()
        except Exception:
            logger.exception("tray callback failed: %s", name)

    def _handle_toggle(self, _icon: object = None, _item: object = None) -> None:
        self._safe("toggle", self._on_toggle)

    def _handle_history(self, _icon: object = None, _item: object = None) -> None:
        if self._on_history is not None:
            self._safe("history", self._on_history)

    def _handle_incognito(self, _icon: object = None, _item: object = None) -> None:
        self.incognito = not self.incognito
        callback = self._on_incognito
        if callback is not None:
            self._safe("incognito", lambda: callback(self.incognito))

    def _handle_quit(self, _icon: object = None, _item: object = None) -> None:
        self._safe("quit", self._on_quit)
