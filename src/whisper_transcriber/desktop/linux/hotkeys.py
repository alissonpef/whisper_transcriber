"""[L] Hotkeys: in-process ``pynput`` on X11; on Wayland the DE calls ``wt trigger``.

The legacy separate daemon (``hotkey_daemon.py`` + ``SIGUSR1``) no longer exists: the
listener runs inside ``wt run``. The GNOME shortcut is registered by
``scripts/install.sh`` (``gsettings``) and calls ``scripts/send_signal.sh``.
"""

from __future__ import annotations

from whisper_transcriber.desktop.hotkeys import (
    ExternalHotkeys,
    PynputHotkeys,
)

__all__ = ["ExternalHotkeys", "PynputHotkeys"]
