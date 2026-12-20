"""Desktop backend selection by OS and session (Section 5.4.1, T1.10).

Rules (first ``available()`` wins; ``desktop.<os>.injector != "auto"`` forces a backend):

- linux x11 -> ``xclip`` | ``xdotool key --clearmodifiers`` | hotkeys ``pynput``
- linux wayland wlroots/Hyprland -> ``wl-clipboard`` | ``wtype`` (-> ``ydotool``) | ``external``
- linux wayland GNOME/KDE -> ``wl-clipboard`` | ``ydotool`` (requires ``ydotoold``) | ``external``
- windows -> Win32 ``ctypes`` | ``SendInput`` (-> ``pynput``) | ``RegisterHotKey`` (-> ``pynput``)
- macos -> ``NSPasteboard`` (-> ``pbcopy``) | ``CGEvent`` Cmd+V (-> ``osascript``) | ``pynput``
- otherwise / no permission -> clipboard only + notification

Backends for other OSes are only imported inside that OS's function (rule 5.6-10).
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from whisper_transcriber.config import Config
from whisper_transcriber.desktop.autostart import autostart_backend
from whisper_transcriber.desktop.base import (
    Backends,
    Clipboard,
    HotkeyBackend,
    Notifier,
    PasteKeystroke,
    PlatformInfo,
    PopupFocus,
)
from whisper_transcriber.desktop.clipboard import PyperclipClipboard
from whisper_transcriber.desktop.hotkeys import (
    ExternalHotkeys,
    PynputHotkeys,
)
from whisper_transcriber.desktop.injector import Injector, InjectorOptions
from whisper_transcriber.desktop.notify import (
    CallbackNotifier,
    LogNotifier,
)
from whisper_transcriber.desktop.paste import PynputPaste
from whisper_transcriber.desktop.session import desktop_family, detect_platform


@dataclass(slots=True)
class Selection:
    clipboard: Clipboard
    paste: PasteKeystroke | None
    hotkeys: HotkeyBackend
    notifier: Notifier
    combo_resolver: Callable[[], str] | None = None
    notes: list[str] = field(default_factory=list)


def select_backends(  # noqa: PLR0913 (explicit platform DI hooks)
    cfg: Config,
    info: PlatformInfo | None = None,
    *,
    popup: PopupFocus | None = None,
    runner: Any | None = None,
    which: Any | None = None,
    env: Mapping[str, str] | None = None,
    win32: Mapping[str, Any] | None = None,
    mac: Mapping[str, Any] | None = None,
) -> Backends:
    info = info or detect_platform(env=env)
    if info.os == "linux":
        selection = _linux(cfg, info, runner=runner, which=which, env=env)
    elif info.os == "windows":
        selection = _windows(cfg, info, win32=win32 or {})
    else:
        selection = _macos(cfg, info, runner=runner, mac=mac)

    combo = cfg.effective_paste_combo_for(info.os)
    injector = Injector(
        selection.clipboard,
        selection.paste,
        selection.notifier,
        options=InjectorOptions(
            mode=cfg.output.mode,
            paste_combo=combo,
            combo_resolver=selection.combo_resolver,
            restore_clipboard=cfg.output.restore_clipboard,
            restore_delay_ms=cfg.output.restore_delay_ms,
            focus_settle_ms=cfg.output.focus_settle_ms,
            popup=popup,
        ),
    )
    return Backends(
        info=info,
        clipboard=selection.clipboard,
        injector=injector,
        hotkeys=selection.hotkeys,
        notifier=selection.notifier,
        autostart=autostart_backend(info.os),
        notes=tuple(selection.notes),
    )


def _first_available(candidates: list[PasteKeystroke], notes: list[str]) -> PasteKeystroke | None:
    for candidate in candidates:
        if candidate.available():
            notes.append(f"paste: {candidate.name}")
            return candidate
        notes.append(f"paste: {candidate.name} unavailable")
    notes.append("paste: no backend; clipboard-only mode")
    return None


def _linux_candidates(
    preference: str, family: str, tools: Mapping[str, PasteKeystroke]
) -> list[PasteKeystroke]:
    if preference == "clipboard":
        return []
    if preference != "auto":
        return [tools[preference]]
    if family == "x11":
        return [tools["xdotool"]]
    if family == "wayland-wlroots":
        return [tools["wtype"], tools["ydotool"]]
    if family == "wayland-gnome":
        return [tools["ydotool"]]
    return [tools["xdotool"], tools["wtype"], tools["ydotool"]]


def _linux(
    cfg: Config,
    info: PlatformInfo,
    *,
    runner: Any | None,
    which: Any | None,
    env: Mapping[str, str] | None,
) -> Selection:

    LinuxClipboard = importlib.import_module(
        "whisper_transcriber.desktop.linux.clipboard"
    ).LinuxClipboard
    NotifySend = importlib.import_module("whisper_transcriber.desktop.linux.notify").NotifySend
    WtypePaste = importlib.import_module("whisper_transcriber.desktop.linux.paste").WtypePaste
    XdotoolPaste = importlib.import_module("whisper_transcriber.desktop.linux.paste").XdotoolPaste
    YdotoolPaste = importlib.import_module("whisper_transcriber.desktop.linux.paste").YdotoolPaste
    terminal_combo_resolver = importlib.import_module(
        "whisper_transcriber.desktop.linux.paste"
    ).terminal_combo_resolver

    dcfg = cfg.desktop.linux
    family = desktop_family(info)
    notes = [f"session: {info.session} ({info.desktop or 'unknown DE'})"]
    tools = {
        "xdotool": XdotoolPaste(runner=runner, which=which),
        "wtype": WtypePaste(runner=runner, which=which),
        "ydotool": YdotoolPaste(runner=runner, which=which, env=env),
    }
    candidates = _linux_candidates(dcfg.injector, family, tools)
    paste = _first_available(candidates, notes)

    combo_resolver = None
    if paste is not None and paste.name == "xdotool" and info.session == "x11":
        combo_resolver = terminal_combo_resolver(
            cfg.effective_paste_combo_for(info.os),
            cfg.output.terminal_paste_combo,
            cfg.output.terminal_classes,
            runner=runner,
        )
        notes.append("terminal: Ctrl+Shift+V by window class")

    # Auto uses in-process pynput on X11; on Wayland the desktop calls `wt trigger`.
    use_pynput = info.session == "x11" if dcfg.hotkeys == "auto" else dcfg.hotkeys == "pynput"
    hotkeys: HotkeyBackend = PynputHotkeys(os_name="linux") if use_pynput else ExternalHotkeys()
    if not use_pynput:
        notes.append("hotkeys: DE calls `wt trigger` (gsettings on GNOME)")

    clipboard = LinuxClipboard(info.session, preference=dcfg.clipboard, runner=runner, which=which)
    notes.append(f"clipboard: {clipboard.tool}")
    notifier: Notifier = (
        NotifySend(runner=runner, which=which) if dcfg.notifier == "notify-send" else LogNotifier()
    )
    return Selection(clipboard, paste, hotkeys, notifier, combo_resolver, notes)


def _windows(cfg: Config, info: PlatformInfo, *, win32: Mapping[str, Any]) -> Selection:

    Win32Clipboard = importlib.import_module(
        "whisper_transcriber.desktop.windows.clipboard"
    ).Win32Clipboard
    RegisterHotkeys = importlib.import_module(
        "whisper_transcriber.desktop.windows.hotkeys"
    ).RegisterHotkeys
    SendInputPaste = importlib.import_module(
        "whisper_transcriber.desktop.windows.paste"
    ).SendInputPaste

    dcfg = cfg.desktop.windows
    notes = [f"elevated process: {'yes' if info.elevated else 'no'}"]
    clipboard: Clipboard
    if dcfg.clipboard == "pyperclip":
        clipboard = PyperclipClipboard()
    else:
        clipboard = Win32Clipboard(
            private=cfg.output.private_clipboard,
            user32=win32.get("user32"),
            kernel32=win32.get("kernel32"),
        )
    notes.append(f"clipboard: {dcfg.clipboard if dcfg.clipboard != 'auto' else 'win32'}")

    sendinput = SendInputPaste(
        user32=win32.get("user32"),
        self_elevated=info.elevated,
        target_elevated=win32.get("target_elevated"),
        skip_elevated=dcfg.skip_paste_when_elevated_target,
    )
    candidates: list[PasteKeystroke]
    if dcfg.injector == "clipboard":
        candidates = []
    elif dcfg.injector == "pynput":
        candidates = [PynputPaste()]
    else:
        candidates = [sendinput, PynputPaste()]
    paste = _first_available(candidates, notes)

    hotkeys: HotkeyBackend
    if dcfg.hotkeys == "pynput":
        hotkeys = PynputHotkeys(os_name="windows")
    elif dcfg.hotkeys == "external":
        hotkeys = ExternalHotkeys()
    else:
        hotkeys = RegisterHotkeys(user32=win32.get("user32"), kernel32=win32.get("kernel32"))
    notes.append(f"hotkeys: {hotkeys.name}")
    return Selection(clipboard, paste, hotkeys, CallbackNotifier(), None, notes)


def _macos_clipboard(cfg: Config, mac: Mapping[str, Any], runner: Any) -> Clipboard:
    if cfg.desktop.macos.clipboard == "pbcopy":
        return PyperclipClipboard()
    clipboard = importlib.import_module("whisper_transcriber.desktop.macos.clipboard")
    result: Clipboard = clipboard.NSPasteboardClipboard(
        private=cfg.output.private_clipboard, appkit=mac.get("appkit"), runner=runner
    )
    return result


def _macos(
    cfg: Config,
    info: PlatformInfo,
    *,
    runner: Any | None = None,
    mac: Mapping[str, Any] | None = None,
) -> Selection:

    MacHotkeys = importlib.import_module("whisper_transcriber.desktop.macos.hotkeys").MacHotkeys
    OsascriptNotifier = importlib.import_module(
        "whisper_transcriber.desktop.macos.notify"
    ).OsascriptNotifier
    CGEventPaste = importlib.import_module("whisper_transcriber.desktop.macos.paste").CGEventPaste
    OsascriptPaste = importlib.import_module(
        "whisper_transcriber.desktop.macos.paste"
    ).OsascriptPaste
    accessibility_trusted = importlib.import_module(
        "whisper_transcriber.desktop.macos.permissions"
    ).accessibility_trusted

    mac = mac or {}
    dcfg = cfg.desktop.macos
    trusted = mac.get("trusted", accessibility_trusted)
    notes = [f"macOS {info.os_version or ''} ({info.arch})".replace("  ", " ")]
    clipboard = _macos_clipboard(cfg, mac, runner)
    notes.append(f"clipboard: {dcfg.clipboard if dcfg.clipboard != 'auto' else 'nspasteboard'}")

    cgevent = CGEventPaste(quartz=mac.get("quartz"), trusted=trusted)
    candidates: list[PasteKeystroke]
    if dcfg.injector == "clipboard":
        candidates = []
    elif dcfg.injector == "osascript":
        candidates = [OsascriptPaste(runner=runner)]
    else:
        candidates = [cgevent, OsascriptPaste(runner=runner)]
    paste = _first_available(candidates, notes)
    if trusted() is False:
        notes.append("Accessibility denied: paste and hotkeys inactive; clipboard mode")

    hotkeys: HotkeyBackend
    if dcfg.hotkeys == "external":
        hotkeys = ExternalHotkeys()
    else:
        hotkeys = MacHotkeys(keyboard_module=mac.get("keyboard"), trusted=trusted)
    notes.append(f"hotkeys: {hotkeys.name}")
    return Selection(clipboard, paste, hotkeys, OsascriptNotifier(runner=runner), None, notes)
