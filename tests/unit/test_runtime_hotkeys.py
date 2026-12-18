"""Who registers the global hotkey: the process itself or an external tool."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from whisper_transcriber import runtime
from whisper_transcriber.config import Config
from whisper_transcriber.runtime import _hotkeys_in_process


@pytest.mark.parametrize(
    ("os_name", "choice", "session", "expected"),
    [
        ("windows", "auto", "", True),
        ("windows", "external", "", False),
        ("macos", "auto", "", True),  # macOS must register global hotkeys.
        ("macos", "pynput", "", True),
        ("macos", "external", "", False),
        ("linux", "auto", "x11", True),
        ("linux", "auto", "wayland", False),
        ("linux", "pynput", "wayland", True),
        ("linux", "external", "x11", False),
    ],
)
def test_hotkeys_in_process(os_name: str, choice: str, session: str, expected: bool) -> None:
    cfg = Config()
    cfg.desktop.windows.hotkeys = choice
    cfg.desktop.macos.hotkeys = choice
    cfg.desktop.linux.hotkeys = choice
    info = SimpleNamespace(os=os_name, session=session)
    assert _hotkeys_in_process(cfg, info) is expected


def test_runtime_cleans_up_after_view_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    stopped: list[str] = []
    session = SimpleNamespace(
        backends=SimpleNamespace(hotkeys=SimpleNamespace(stop=lambda: stopped.append("hotkeys"))),
        history=SimpleNamespace(close=lambda: stopped.append("history")),
    )
    icon = SimpleNamespace(stop=lambda: stopped.append("tray"))
    monkeypatch.setattr(runtime, "_setup_session", lambda *_args: (session, object()))
    monkeypatch.setattr(runtime, "_start_hotkeys", lambda *_args: None)
    monkeypatch.setattr(runtime, "_start_tray", lambda *_args: icon)

    def fail(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("view failed")

    monkeypatch.setattr(runtime, "_run_view", fail)
    with pytest.raises(RuntimeError, match="view failed"):
        runtime._run(Config(), runtime._IpcRouter(), tray=False, record=False)
    assert stopped == ["hotkeys", "tray", "history"]
