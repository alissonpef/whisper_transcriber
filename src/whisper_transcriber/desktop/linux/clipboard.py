"""[L] Per-session clipboard (G15): Wayland -> ``wl-copy``/``wl-paste``; X11 -> ``xclip``.

On write, ``stdout``/``stderr`` go to ``DEVNULL``: ``xclip`` and ``wl-copy`` leave a
child process serving the clipboard, and a captured pipe would make ``run()`` wait
until timeout.
"""

from __future__ import annotations

import subprocess
from collections.abc import Sequence

from whisper_transcriber.desktop.clipboard import PyperclipClipboard
from whisper_transcriber.desktop.linux._run import Runner, Which, default_runner, default_which
from whisper_transcriber.logging_setup import get_logger

log = get_logger("desktop.linux.clipboard")

_TOOLS: dict[str, tuple[list[str], list[str]]] = {
    # nome: (comando de escrita, comando de leitura)
    "wl-clipboard": (["wl-copy"], ["wl-paste", "--no-newline", "--type", "text"]),
    "xclip": (["xclip", "-selection", "clipboard"], ["xclip", "-selection", "clipboard", "-o"]),
    "xsel": (["xsel", "--clipboard", "--input"], ["xsel", "--clipboard", "--output"]),
}


def tool_order(session: str, preference: str = "auto") -> list[str]:
    if preference not in ("auto", ""):
        return [preference]
    if session == "wayland":
        return ["wl-clipboard", "xclip", "xsel", "pyperclip"]
    return ["xclip", "xsel", "wl-clipboard", "pyperclip"]


class LinuxClipboard:
    def __init__(
        self,
        session: str,
        *,
        preference: str = "auto",
        runner: Runner | None = None,
        which: Which | None = None,
    ) -> None:
        self.session = session
        self.order = tool_order(session, preference)
        self._run = runner or default_runner
        self._which = which or default_which
        self._fallback = PyperclipClipboard()

    def available_tools(self) -> list[str]:
        found = []
        for name in self.order:
            if name == "pyperclip" or self._which(_TOOLS[name][0][0]):
                found.append(name)
        return found

    @property
    def tool(self) -> str:
        tools = self.available_tools()
        return tools[0] if tools else "none"

    def read(self) -> str:
        for name in self.available_tools():
            if name == "pyperclip":
                return self._fallback.read()
            try:
                result = self._run(_TOOLS[name][1], capture_output=True)
            except (OSError, subprocess.SubprocessError):
                continue
            if result.returncode == 0:
                return result.stdout or ""
        return ""

    def write(self, text: str) -> bool:
        for name in self.available_tools():
            if name == "pyperclip":
                return self._fallback.write(text)
            if self._write_with(_TOOLS[name][0], text):
                return True
            log.debug("clipboard: %s failed", name)
        log.warning("clipboard: no backend succeeded in copying")
        return False

    def _write_with(self, command: Sequence[str], text: str) -> bool:
        try:
            result = self._run(
                command,
                input=text,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except (OSError, subprocess.SubprocessError):
            return False
        return result.returncode == 0
