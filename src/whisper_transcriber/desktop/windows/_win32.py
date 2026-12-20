"""[W] Win32 ``ctypes`` declarations with explicit ``argtypes``/``restype`` (T1.10W).

Without ``argtypes``, 64-bit handles are truncated to 32-bit ``int`` and the process
crashes intermittently. DLLs are loaded on demand (:func:`user32`, etc.).
"""

from __future__ import annotations

import ctypes
import sys
from ctypes import wintypes
from functools import cache
from typing import Any

ULONG_PTR = ctypes.c_size_t
LRESULT = ctypes.c_ssize_t

INPUT_KEYBOARD = 1
KEYEVENTF_KEYUP = 0x0002
VK_SHIFT = 0x10
VK_CONTROL = 0x11
VK_MENU = 0x12
VK_LWIN = 0x5B
VK_RWIN = 0x5C
WM_HOTKEY = 0x0312
WM_QUIT = 0x0012
CF_UNICODETEXT = 13
GMEM_MOVEABLE = 0x0002
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
TOKEN_QUERY = 0x0008
TOKEN_ELEVATION_CLASS = 20  # TokenElevation
ERROR_ACCESS_DENIED = 5


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUTUNION(ctypes.Union):
    _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT)]


class INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [("type", wintypes.DWORD), ("u", _INPUTUNION)]


class MSG(ctypes.Structure):
    _fields_ = [
        ("hwnd", wintypes.HWND),
        ("message", wintypes.UINT),
        ("wParam", wintypes.WPARAM),
        ("lParam", wintypes.LPARAM),
        ("time", wintypes.DWORD),
        ("pt", wintypes.POINT),
        ("lPrivate", wintypes.DWORD),
    ]


class TOKEN_ELEVATION(ctypes.Structure):
    _fields_ = [("TokenIsElevated", wintypes.DWORD)]


def key_input(vk: int, *, up: bool = False) -> INPUT:
    event = INPUT(type=INPUT_KEYBOARD)
    event.ki = KEYBDINPUT(
        wVk=vk, wScan=0, dwFlags=KEYEVENTF_KEYUP if up else 0, time=0, dwExtraInfo=0
    )
    return event


def _declare(fn: Any, restype: Any, *argtypes: Any) -> None:
    fn.restype = restype
    fn.argtypes = list(argtypes)


def _win_dll(name: str) -> Any:
    if sys.platform != "win32":
        raise OSError(f"Windows DLL loading is unavailable on {sys.platform}: {name}")
    return ctypes.WinDLL(name, use_last_error=True)


@cache
def user32() -> Any:
    dll = _win_dll("user32")
    w = wintypes
    _declare(dll.SendInput, w.UINT, w.UINT, ctypes.POINTER(INPUT), ctypes.c_int)
    _declare(dll.GetAsyncKeyState, w.SHORT, ctypes.c_int)
    _declare(dll.GetForegroundWindow, w.HWND)
    _declare(dll.GetWindowThreadProcessId, w.DWORD, w.HWND, ctypes.POINTER(w.DWORD))
    _declare(dll.RegisterHotKey, w.BOOL, w.HWND, ctypes.c_int, w.UINT, w.UINT)
    _declare(dll.UnregisterHotKey, w.BOOL, w.HWND, ctypes.c_int)
    _declare(dll.GetMessageW, w.BOOL, ctypes.POINTER(MSG), w.HWND, w.UINT, w.UINT)
    _declare(dll.PostThreadMessageW, w.BOOL, w.DWORD, w.UINT, w.WPARAM, w.LPARAM)
    _declare(dll.OpenClipboard, w.BOOL, w.HWND)
    _declare(dll.CloseClipboard, w.BOOL)
    _declare(dll.EmptyClipboard, w.BOOL)
    _declare(dll.GetClipboardData, w.HANDLE, w.UINT)
    _declare(dll.SetClipboardData, w.HANDLE, w.UINT, w.HANDLE)
    _declare(dll.IsClipboardFormatAvailable, w.BOOL, w.UINT)
    _declare(dll.RegisterClipboardFormatW, w.UINT, w.LPCWSTR)
    return dll


@cache
def kernel32() -> Any:
    dll = _win_dll("kernel32")
    w = wintypes
    _declare(dll.GlobalAlloc, w.HGLOBAL, w.UINT, ctypes.c_size_t)
    _declare(dll.GlobalLock, w.LPVOID, w.HGLOBAL)
    _declare(dll.GlobalUnlock, w.BOOL, w.HGLOBAL)
    _declare(dll.GlobalFree, w.HGLOBAL, w.HGLOBAL)
    _declare(dll.GetCurrentThreadId, w.DWORD)
    _declare(dll.OpenProcess, w.HANDLE, w.DWORD, w.BOOL, w.DWORD)
    _declare(dll.CloseHandle, w.BOOL, w.HANDLE)
    return dll


@cache
def advapi32() -> Any:
    dll = _win_dll("advapi32")
    w = wintypes
    _declare(dll.OpenProcessToken, w.BOOL, w.HANDLE, w.DWORD, ctypes.POINTER(w.HANDLE))
    _declare(
        dll.GetTokenInformation,
        w.BOOL,
        w.HANDLE,
        ctypes.c_int,
        w.LPVOID,
        w.DWORD,
        ctypes.POINTER(w.DWORD),
    )
    return dll


def last_error() -> int:
    if sys.platform != "win32":
        return 0
    return int(ctypes.get_last_error())


def process_elevated(pid: int) -> bool | None:
    """Is the process token elevated? ``None`` if unknown (heuristic, [NV])."""
    k32, adv = kernel32(), advapi32()
    handle = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        # A higher-integrity process can deny even limited queries.
        return True if last_error() == ERROR_ACCESS_DENIED else None
    try:
        token = wintypes.HANDLE()
        if not adv.OpenProcessToken(handle, TOKEN_QUERY, ctypes.byref(token)):
            return True if last_error() == ERROR_ACCESS_DENIED else None
        try:
            elevation = TOKEN_ELEVATION()
            size = wintypes.DWORD()
            ok = adv.GetTokenInformation(
                token,
                TOKEN_ELEVATION_CLASS,
                ctypes.byref(elevation),
                ctypes.sizeof(elevation),
                ctypes.byref(size),
            )
            return bool(elevation.TokenIsElevated) if ok else None
        finally:
            k32.CloseHandle(token)
    finally:
        k32.CloseHandle(handle)


def foreground_pid(u32: Any | None = None) -> int:
    u32 = u32 or user32()
    hwnd = u32.GetForegroundWindow()
    if not hwnd:
        return 0
    pid = wintypes.DWORD()
    u32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    return int(pid.value)
