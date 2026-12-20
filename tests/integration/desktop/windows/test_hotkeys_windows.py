"""[W] RegisterHotKey: MOD_NOREPEAT, same loop thread, and explicit failure (rule 5.6-8)."""

from __future__ import annotations

import threading
import time

import pytest

from tests.fakes import FakeWin32
from whisper_transcriber.desktop.hotkey_spec import MOD_CONTROL, MOD_NOREPEAT, MOD_SHIFT
from whisper_transcriber.desktop.windows.hotkeys import RegisterHotkeys

pytestmark = pytest.mark.windows


def test_registerhotkey_flags_include_norepeat() -> None:

    fake = FakeWin32()
    backend = RegisterHotkeys(user32=fake, kernel32=fake)
    fired: list[str] = []
    errors = backend.start(
        {"dictate": "ctrl+shift+space", "ask": "ctrl+shift+alt+space"}, fired.append
    )
    try:
        assert errors == []
        (id1, mods1, vk1), (_id2, mods2, _vk2) = fake.registered
        assert mods1 == MOD_CONTROL | MOD_SHIFT | MOD_NOREPEAT and vk1 == 0x20
        assert all(m & MOD_NOREPEAT for m in (mods1, mods2))
        fake.press_hotkey(id1)
        deadline = time.monotonic() + 2
        while not fired and time.monotonic() < deadline:
            time.sleep(0.005)
        assert fired == ["dictate"]
    finally:
        backend.stop()
    # Registration and message loop must run on the SAME thread (not the caller's thread).
    assert len(set(fake.thread_ids)) == 1 and fake.thread_ids[0] != threading.get_ident()
    assert sorted(fake.unregistered) == sorted(r[0] for r in fake.registered)
    assert fake.posted and fake.posted[-1][1] == FakeWin32.WM_QUIT


def test_register_failure_reported_not_hooked() -> None:

    fake = FakeWin32()
    fake.busy_combos.add((MOD_CONTROL | MOD_SHIFT, 0x20))  # Another app owns Ctrl+Shift+Space.
    backend = RegisterHotkeys(user32=fake, kernel32=fake)
    errors = backend.start({"dictate": "ctrl+shift+space", "cancel": ""}, lambda a: None)
    backend.stop()
    assert errors == [
        "hotkeys.dictate: 'ctrl+shift+space' is already in use by another application"
    ]
    assert fake.registered == []
    assert backend.registered == {}


def test_invalid_combo_reported() -> None:

    fake = FakeWin32()
    errors = RegisterHotkeys(user32=fake, kernel32=fake).start({"ask": "ctrl+spce"}, print)
    assert errors and "spce" in errors[0]


def test_real_registerhotkey_roundtrip() -> None:
    """With real user32: registers an unlikely combo and unregisters without error."""

    backend = RegisterHotkeys()
    errors = backend.start({"dictate": "ctrl+shift+alt+f19"}, lambda a: None)
    try:
        assert errors == []
        assert list(backend.registered.values()) == ["dictate"]
    finally:
        backend.stop()
    assert backend.registered == {}
