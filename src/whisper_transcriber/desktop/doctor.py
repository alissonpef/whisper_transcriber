"""``wt doctor`` (RF-13): OS, backends and why, tools, GPU, models, and paths.

Never raises an exception for missing components: each check becomes a field and, if
applicable, an item in ``problems``. Does not load models (only checks local cache).
"""

from __future__ import annotations

import importlib
import importlib.util
import logging
import platform
import shutil
import sqlite3
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download

from whisper_transcriber import __version__
from whisper_transcriber.config import Config
from whisper_transcriber.desktop.base import PlatformInfo
from whisper_transcriber.desktop.factory import select_backends
from whisper_transcriber.desktop.session import desktop_family, detect_platform
from whisper_transcriber.ipc import AppNotRunning, ipc_address, send_action
from whisper_transcriber.llm.gemini import api_key_from_env
from whisper_transcriber.logging_setup import redacted_exception
from whisper_transcriber.model_revisions import GGUF_REVISIONS, WHISPER_REVISIONS
from whisper_transcriber.stt.faster_whisper_stt import (
    find_cuda_dlls,
    prepare_cuda_dlls,
    resolve_compute_type,
    resolve_device,
)
from whisper_transcriber.tts.piper_tts import voice_installed

LINUX_TOOLS = ("xdotool", "ydotool", "wtype", "wl-copy", "wl-paste", "xclip", "notify-send")


_logger = logging.getLogger(__name__)


def fts5_available() -> bool:
    try:
        conn = sqlite3.connect(":memory:")
        try:
            conn.execute("CREATE VIRTUAL TABLE temp.__fts5_probe USING fts5(x)")
        finally:
            conn.close()
    except sqlite3.Error:
        return False
    else:
        return True


def tk_version() -> str | None:
    try:
        tkinter = importlib.import_module("tkinter")

        return str(tkinter.TkVersion)
    except (ImportError, AttributeError, OSError, RuntimeError):
        return None


def _cuda_devices_default() -> int:
    ctranslate2 = importlib.import_module("ctranslate2")

    return int(ctranslate2.get_cuda_device_count())


def _mps_devices() -> int | None:
    """Informational only (RF-13): CTranslate2 does not use MPS; ``None`` = function absent."""
    try:
        ctranslate2 = importlib.import_module("ctranslate2")

        fn = getattr(ctranslate2, "get_mps_device_count", None)
        return int(fn()) if fn else None
    except (ImportError, OSError, RuntimeError, ValueError):
        return None


def macos_accessibility(listener: Any | None = None) -> bool | None:
    """[M] RF-37: ``pynput`` ``IS_TRUSTED``; ``None`` = could not check."""
    try:
        if listener is None:
            listener = importlib.import_module("pynput.keyboard").Listener
        trusted = getattr(listener, "IS_TRUSTED", None)
        return None if trusted is None else bool(trusted)
    except (ImportError, AttributeError, OSError, RuntimeError):
        return None


def _whisper_cached(model: str, revision: str = "") -> bool:
    try:
        download_model = importlib.import_module("faster_whisper.utils").download_model

        download_model(
            model, local_files_only=True, revision=revision or WHISPER_REVISIONS.get(model)
        )
    except Exception as exc:  # Keep Whisper cache probe failures inside this boundary.
        _logger.debug(
            "Whisper cache probe failed (%s)", type(exc).__name__, exc_info=redacted_exception(exc)
        )
        return False
    else:
        return True


def _llm_status(cfg: Config, llama_module: Any | None) -> dict[str, Any]:
    status: dict[str, Any] = {"enabled": cfg.llm.local.enabled}
    module = llama_module
    if module is None:
        try:
            importlib.import_module("llama_cpp")
            module = sys.modules["llama_cpp"]
        except ImportError:
            module = None
    status["installed"] = module is not None
    try:
        status["gpu_offload"] = bool(module.llama_supports_gpu_offload()) if module else False
    except Exception as exc:  # Keep local LLM capability probe failures inside this boundary.
        _logger.debug(
            "Local llm capability probe failed (%s)",
            type(exc).__name__,
            exc_info=redacted_exception(exc),
        )
        status["gpu_offload"] = False
    if cfg.llm.local.model_path.strip():
        path = cfg.expand(cfg.llm.local.model_path, Path())
        status["model"] = str(path)
        status["cached"] = path.is_file()
    else:
        status["model"] = f"{cfg.llm.local.repo_id}/{cfg.llm.local.filename}"
        try:
            hf_hub_download(
                cfg.llm.local.repo_id,
                cfg.llm.local.filename,
                local_files_only=True,
                revision=cfg.llm.local.revision or GGUF_REVISIONS.get(cfg.llm.local.repo_id),
            )
            status["cached"] = True
        except Exception as exc:  # Keep local LLM capability probe failures inside this boundary.
            _logger.debug(
                "Local llm capability probe failed (%s)",
                type(exc).__name__,
                exc_info=redacted_exception(exc),
            )
            status["cached"] = False
    return status


def module_installed(name: str) -> bool:
    """Check if module exists without importing it (heavy optional extras)."""

    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _tts_status(cfg: Config) -> dict[str, Any]:

    return {
        "engine": cfg.tts.engine,
        "installed": module_installed("piper_tts"),
        "voice": cfg.tts.voice,
        "voice_installed": voice_installed(cfg.voices_dir, cfg.tts.voice),
        "voices_dir": str(cfg.voices_dir),
    }


def _cloud_status(cfg: Config) -> dict[str, Any]:

    # Report key availability without exposing the key or importing the SDK.
    return {
        "backend": cfg.ask.backend,
        "gemini_enabled": cfg.llm.gemini.enabled and not cfg.privacy.offline,
        "api_key": api_key_from_env(cfg.llm.gemini) is not None,
        "model": cfg.llm.gemini.model,
        "cloud_clipboard": cfg.privacy.cloud_clipboard,
    }


def _audio_status(cfg: Config, sd_module: Any | None) -> dict[str, Any]:
    try:
        sd = sd_module
        if sd is None:
            sd = importlib.import_module("sounddevice")
        device = sd.query_devices(kind="input")
        api = sd.query_hostapis(device["hostapi"])["name"]
        return {
            "ok": True,
            "default_input": device["name"],
            "host_api": api,
            "configured": cfg.audio.input_device or "(default)",
        }
    except Exception as exc:  # Keep audio backend probe failures inside this boundary.
        _logger.debug(
            "Audio backend probe failed (%s)", type(exc).__name__, exc_info=redacted_exception(exc)
        )
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def _hotkey_probe(cfg: Config, info: PlatformInfo, app_running: bool) -> dict[str, Any]:
    if info.os != "windows" or cfg.desktop.windows.hotkeys == "external":
        return {}
    if app_running:
        return {"registered": None, "note": "running app already owns the hotkey"}
    try:
        RegisterHotkeys = importlib.import_module(
            "whisper_transcriber.desktop.windows.hotkeys"
        ).RegisterHotkeys

        backend = RegisterHotkeys()
        errors = backend.start({"dictate": cfg.hotkeys.dictate}, lambda _a: None)
        backend.stop()
    except Exception as exc:  # Keep hotkey registration probe failures inside this boundary.
        _logger.debug(
            "Hotkey registration probe failed (%s)",
            type(exc).__name__,
            exc_info=redacted_exception(exc),
        )
        return {"registered": False, "errors": [f"{type(exc).__name__}: {exc}"]}
    else:
        return {"registered": not errors, "errors": errors}


@dataclass(slots=True)
class DoctorOptions:
    info: PlatformInfo | None = None
    cuda_devices: Callable[[], int] | None = None
    llama_module: Any | None = None
    sd_module: Any | None = None
    which: Callable[[str], str | None] = shutil.which
    app_running: bool | None = None
    check_models: bool = True
    probe_hotkey: bool = True


def _platform_status(
    cfg: Config,
    info: PlatformInfo,
    options: DoctorOptions,
    running: bool,
    problems: list[str],
) -> dict[str, Any]:
    if info.os == "macos":
        microphone_ok = importlib.import_module(
            "whisper_transcriber.desktop.macos.permissions"
        ).microphone_ok
        trusted = macos_accessibility()
        mic = microphone_ok(sd_module=options.sd_module)
        if mic is False:
            problems.append(
                "Microphone denied: System Settings -> Privacy & Security -> Microphone "
                "for the terminal/app running whisper-transcriber"
            )
        if trusted is False:
            problems.append(
                "Accessibility denied: System Settings -> Privacy & Security -> "
                "Accessibility (and Input Monitoring) for the terminal/app"
            )
        return {"accessibility": trusted, "microphone": mic}
    if info.os == "windows":
        applied = prepare_cuda_dlls(cfg.stt.cuda_dll_dirs) if cfg.stt.cuda_dll_dirs else []
        dlls = find_cuda_dlls()
        hotkey = _hotkey_probe(cfg, info, running) if options.probe_hotkey else {}
        if hotkey.get("registered") is False:
            problems.extend(hotkey.get("errors") or ["global hotkey not registered"])
        return {
            "elevated": info.elevated,
            "cuda_dll_dirs": applied,
            "cuda_dlls": dlls,
            "hotkey": hotkey,
        }
    return {}


def _stt_status(
    cfg: Config,
    info: PlatformInfo,
    options: DoctorOptions,
    report: dict[str, Any],
    problems: list[str],
) -> None:
    stt = cfg.stt
    cuda_count = 0
    try:
        cuda_count = (options.cuda_devices or _cuda_devices_default)()
    except Exception as exc:  # Keep CUDA capability probe failures inside this boundary.
        _logger.debug(
            "Cuda capability probe failed (%s)",
            type(exc).__name__,
            exc_info=redacted_exception(exc),
        )
        report.setdefault("notes", []).append(f"CUDA: {type(exc).__name__}")
    device = resolve_device(stt.device, info.os, lambda: cuda_count)
    if (
        device == "cuda"
        and info.os == "windows"
        and not all(report["windows"]["cuda_dlls"].values())
    ):
        problems.append(
            "NVIDIA GPU present, but cublas64_12.dll/cublasLt64_12.dll failed to load: "
            "STT will run on CPU (configure stt.cuda_dll_dirs)"
        )
        device = "cpu"
    report["stt"] = {
        "model": stt.model,
        "device": device,
        "compute_type": resolve_compute_type(stt.compute_type, device),
        "cuda_devices": cuda_count,
        "mps_devices": _mps_devices() if info.os == "macos" else None,
        "cached": _whisper_cached(stt.model, stt.revision) if options.check_models else None,
    }
    if options.check_models and not report["stt"]["cached"]:
        problems.append(f"Whisper model '{stt.model}' is not cached (downloads on first use)")


def _app_running(cfg: Config) -> bool:
    try:
        send_action("ping", paths=cfg.paths, timeout_s=1.0)
    except (AppNotRunning, TimeoutError, ValueError, EOFError, OSError):
        return False
    else:
        return True


def _history_status(cfg: Config) -> dict[str, Any]:
    fts5 = fts5_available()
    return {
        "enabled": cfg.history.enabled,
        "path": str(cfg.history_file),
        "fts5": fts5,
        "search": "FTS5" if fts5 else "FTS5: unavailable (LIKE fallback)",
    }


def collect(cfg: Config, options: DoctorOptions | None = None) -> dict[str, Any]:
    options = options or DoctorOptions()
    info = options.info or detect_platform()
    which = options.which

    problems: list[str] = []
    report: dict[str, Any] = {
        "version": __version__,
        "system": {
            "os": info.os,
            "os_version": info.os_version,
            "arch": info.arch,
            "python": platform.python_version(),
            "session": info.session,
            "desktop": info.desktop,
            "family": desktop_family(info),
            "elevated": info.elevated,
        },
        "config": {
            "file": str(cfg.paths.config_file),
            "loaded_from": str(cfg.source) if cfg.source else None,
            "offline": cfg.privacy.offline,
        },
        "paths": {k: str(v) for k, v in cfg.paths.as_dict().items()},
    }

    app_running = options.app_running if options.app_running is not None else _app_running(cfg)
    report["app"] = {"running": app_running}

    backends = select_backends(cfg, info, which=which)
    addr = ipc_address(cfg.paths, info.os)
    report["backends"] = {
        "clipboard": getattr(backends.clipboard, "tool", type(backends.clipboard).__name__),
        "paste": backends.injector.method,
        "hotkeys": backends.hotkeys.name,
        "notifier": type(backends.notifier).__name__,
        "autostart": type(backends.autostart).__name__,
        "ipc": addr.family,
        "notes": list(backends.notes),
    }
    if backends.injector.method == "clipboard_only" and cfg.output.mode == "paste":
        problems.append("no paste backend available: text will only be copied to the clipboard")

    if info.os == "linux":
        tools = {name: which(name) is not None for name in LINUX_TOOLS}
        ydotool = report["backends"]["paste"] == "ydotool"
        report["linux"] = {"tools": tools, "ydotool_active": ydotool}

    if info.os in ("macos", "windows"):
        report[info.os] = _platform_status(cfg, info, options, app_running, problems)
    _stt_status(cfg, info, options, report, problems)

    report["llm"] = _llm_status(cfg, options.llama_module)
    report["cloud"] = _cloud_status(cfg)
    report["tts"] = _tts_status(cfg)
    if cfg.ask.enabled and cfg.ask.speak and not report["tts"]["voice_installed"]:
        problems.append(f"voice {cfg.tts.voice} missing: run `wt tts download {cfg.tts.voice}`")
    report["audio"] = _audio_status(cfg, options.sd_module)
    if not report["audio"]["ok"]:
        problems.append(f"microphone: {report['audio']['error']}")
    report["history"] = _history_status(cfg)
    report["tk"] = {"version": tk_version()}
    report["problems"] = problems
    return report


def _show(value: Any) -> str:
    if value is True:
        return "yes"
    if value is False:
        return "no"
    if value is None or value in ("", []):
        return "—"
    return str(value)


def render(report: Mapping[str, Any]) -> str:
    lines = [f"whisper-transcriber {report['version']}"]
    for section, values in report.items():
        if section in ("version", "problems") or not isinstance(values, Mapping):
            continue
        lines.append(f"\n[{section}]")
        for key, value in values.items():
            if isinstance(value, Mapping):
                inner = ", ".join(f"{k}={_show(v)}" for k, v in value.items())
                lines.append(f"  {key}: {inner or '—'}")
            elif isinstance(value, list) and value:
                lines.append(f"  {key}:")
                lines.extend(f"    - {item}" for item in value)
            else:
                lines.append(f"  {key}: {_show(value)}")
    problems = report.get("problems") or []
    lines.append("\n[problems]" if problems else "\nNo problems found.")
    lines.extend(f"  ! {p}" for p in problems)
    return "\n".join(lines)
