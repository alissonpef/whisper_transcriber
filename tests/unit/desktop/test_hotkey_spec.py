from __future__ import annotations

import pytest

from whisper_transcriber.desktop.hotkey_spec import (
    MOD_ALT,
    MOD_CONTROL,
    MOD_NOREPEAT,
    MOD_SHIFT,
    HotkeyError,
    parse_hotkey,
    to_gsettings,
    to_pynput,
    to_win32,
)


@pytest.mark.parametrize(
    "text",
    [
        "ctrl+shift+space",
        "Ctrl+Shift+Space",
        "<Control><Shift>space",
        "<Primary><Shift>space",
        "<ctrl>+<shift>+space",
        "<ctrl>+<shift>+<space>",
        "shift+ctrl+space",
    ],
)
def test_parse_canonical_and_legacy_gnome_format(text: str) -> None:
    spec = parse_hotkey(text)
    assert spec.modifiers == frozenset({"ctrl", "shift"})
    assert spec.key == "space"
    assert spec.canonical == "ctrl+shift+space"


def test_parse_option_alias_and_function_keys() -> None:
    assert parse_hotkey("ctrl+shift+option+space", os_name="macos").canonical == (
        "ctrl+shift+alt+space"
    )
    assert parse_hotkey("alt+f9").canonical == "alt+f9"
    assert parse_hotkey("<Control><Alt>Return").canonical == "ctrl+alt+enter"


def test_to_gsettings_pynput_win32() -> None:
    dictate = parse_hotkey("ctrl+shift+space")
    ask_clip = parse_hotkey("ctrl+shift+alt+c")
    assert to_gsettings(dictate) == "<Control><Shift>space"
    assert to_gsettings(ask_clip) == "<Control><Shift><Alt>c"
    assert to_gsettings(parse_hotkey("ctrl+f5")) == "<Control>F5"
    assert to_pynput(dictate) == "<ctrl>+<shift>+<space>"
    assert to_pynput(ask_clip) == "<ctrl>+<shift>+<alt>+c"
    assert to_win32(dictate) == (MOD_CONTROL | MOD_SHIFT | MOD_NOREPEAT, 0x20)
    assert to_win32(ask_clip) == (MOD_CONTROL | MOD_SHIFT | MOD_ALT | MOD_NOREPEAT, ord("C"))
    assert to_win32(parse_hotkey("ctrl+f12")) == (MOD_CONTROL | MOD_NOREPEAT, 0x7B)


def test_cmd_rejected_outside_macos() -> None:
    with pytest.raises(HotkeyError, match="'cmd' is only supported on macOS"):
        parse_hotkey("cmd+shift+space", os_name="linux")
    with pytest.raises(HotkeyError, match="'cmd' is only supported on macOS"):
        parse_hotkey("cmd+shift+space", os_name="windows")
    assert parse_hotkey("cmd+shift+space", os_name="macos").canonical == "shift+cmd+space"


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "empty"),
        ("ctrl+shift+spce", "unknown key 'spce'"),
        ("hyper+space", "unknown modifier 'hyper'"),
        ("space", "at least one modifier"),
        ("ctrl+shift", "missing final key"),
    ],
)
def test_invalid_hotkeys(text: str, message: str) -> None:
    with pytest.raises(HotkeyError, match=message):
        parse_hotkey(text)
