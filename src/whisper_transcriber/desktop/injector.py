"""Common orchestration for text output (RF-05, RF-06, RF-35; rule 5.6-6).

Order, identical across all 3 OSes:

1. ``prev = clipboard.read()``;
2. ``clipboard.write(text)``;
3. if the popup has focus: hide it and wait ``focus_settle_ms``;
4. backend checks (e.g., [W] elevated app -> clipboard only, RF-36);
5. ``paste.send(combo)``;
6. after ``restore_delay_ms``, if ``restore_clipboard`` and the clipboard **still**
   contains ``text``: ``clipboard.write(prev)``. Never restores if the user copied something else.

Any failure falls back to "clipboard only + notification".
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

from whisper_transcriber.desktop.base import (
    Clipboard,
    InjectResult,
    Notifier,
    PasteError,
    PasteKeystroke,
    PopupFocus,
)
from whisper_transcriber.logging_setup import get_logger, redacted_exception

log = get_logger("desktop.injector")

COPIED_TITLE = "Text copied"
COPIED_BODY = "Paste with {combo} in the application."
ELEVATED_BODY = "App running as administrator: paste with Ctrl+V."


@dataclass(slots=True)
class InjectorOptions:
    mode: str = "paste"
    paste_combo: str = "ctrl+v"
    combo_resolver: Callable[[], str] | None = None
    restore_clipboard: bool = True
    restore_delay_ms: int = 400
    focus_settle_ms: int = 120
    popup: PopupFocus | None = None
    sleep: Callable[[float], None] = time.sleep


class Injector:
    def __init__(
        self,
        clipboard: Clipboard,
        paste: PasteKeystroke | None,
        notifier: Notifier,
        *,
        options: InjectorOptions | None = None,
    ) -> None:
        options = options or InjectorOptions()
        self.clipboard = clipboard
        self.paste = paste
        self.notifier = notifier
        self.mode = options.mode
        self.paste_combo = options.paste_combo
        self.combo_resolver = options.combo_resolver
        self.restore_clipboard = options.restore_clipboard
        self.restore_delay_ms = options.restore_delay_ms
        self.focus_settle_ms = options.focus_settle_ms
        self.popup = options.popup
        self._sleep = options.sleep

    @property
    def method(self) -> str:
        if self.mode != "paste":
            return "clipboard_only" if self.mode == "clipboard" else "none"
        return self.paste.name if self.paste is not None else "clipboard_only"

    def begin_session(self) -> None:
        """Called at recording start ([W] saves target window, RF-35)."""
        remember = getattr(self.paste, "remember_target", None)
        if callable(remember):
            try:
                remember()
            except Exception:
                log.debug("remember_target failed", exc_info=True)

    def inject(self, text: str) -> InjectResult:
        if self.mode == "none" or not text:
            return InjectResult("none", False)
        previous = self.clipboard.read()
        if not self.clipboard.write(text):
            log.warning("failed to write to clipboard")
            self._notify("Copy failed", "Could not write to clipboard.")
            return InjectResult("clipboard_only", False, "clipboard_write_failed")
        if self.mode == "clipboard":
            return InjectResult("clipboard_only", False)

        combo = self._combo()
        if self.paste is None or not self.paste.available():
            self._notify(COPIED_TITLE, COPIED_BODY.format(combo=combo))
            return InjectResult("clipboard_only", False, "no_paste_backend")

        self._hide_popup()
        blocked = self._precheck()
        if blocked is not None:
            body = ELEVATED_BODY if blocked == "elevated_target" else COPIED_BODY
            self._notify(COPIED_TITLE, body.format(combo=combo))
            return InjectResult("clipboard_only", False, blocked)

        error = self._send_paste(combo)
        if error is not None:
            self._notify(COPIED_TITLE, COPIED_BODY.format(combo=combo))
        else:
            self._restore(previous, text)
        return InjectResult(self.paste.name, error is None, error)

    def _send_paste(self, combo: str) -> str | None:
        if self.paste is None:
            return "no_paste_backend"
        try:
            self.paste.send(combo)
        except Exception as exc:  # Keep paste fallback failures inside this boundary.
            if isinstance(exc, PasteError):
                log.warning("paste failed (%s): %s", self.paste.name, exc.code)
                code = exc.code
            else:
                log.warning(
                    "Paste fallback failed (%s)",
                    type(exc).__name__,
                    exc_info=redacted_exception(exc),
                )
                code = type(exc).__name__
            return code
        return None

    def _combo(self) -> str:
        if self.combo_resolver is not None:
            try:
                return self.combo_resolver()
            except Exception:
                log.debug("combo_resolver failed", exc_info=True)
        return self.paste_combo

    def _hide_popup(self) -> None:
        popup = self.popup
        if popup is None:
            return
        try:
            focused = popup.has_focus()
        except Exception as exc:  # Keep popup focus probe failures inside this boundary.
            log.debug(
                "Popup focus probe failed (%s)",
                type(exc).__name__,
                exc_info=redacted_exception(exc),
            )
            focused = False
        if focused:
            popup.hide()
            self._sleep(self.focus_settle_ms / 1000)

    def _precheck(self) -> str | None:
        check = getattr(self.paste, "precheck", None)
        if not callable(check):
            return None
        try:
            result = check()
            return result if isinstance(result, str) else None
        except Exception:
            log.debug("precheck failed", exc_info=True)
            return None

    def _restore(self, previous: str, text: str) -> None:
        if not self.restore_clipboard or not previous or previous == text:
            return
        self._sleep(self.restore_delay_ms / 1000)
        if self.clipboard.read() != text:
            log.info("clipboard changed during paste; not restored")
            return
        self.clipboard.write(previous)

    def _notify(self, title: str, body: str) -> None:
        try:
            self.notifier.notify(title, body)
        except Exception:
            log.debug("notification failed", exc_info=True)
