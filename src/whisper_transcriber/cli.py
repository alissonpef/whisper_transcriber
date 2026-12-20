"""CLI ``wt`` (Section 5.10). Heavy imports are lazy: ``wt trigger`` does not import numpy.

Exit codes: ``0`` ok, ``1`` usage/config error, ``2`` app is not running
(``trigger``), ``3`` resource unavailable.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import json
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from whisper_transcriber.cli_history import cmd_history
from whisper_transcriber.cli_parser import Handler, build_cli_parser
from whisper_transcriber.config import Config, load_config

EXIT_OK = 0
EXIT_USAGE = 1
EXIT_NOT_RUNNING = 2
EXIT_UNAVAILABLE = 3

TRIGGER_ACTIONS = ("dictate", "ask", "ask-clipboard", "cancel", "show", "ping")

# [W] Launch detached from the caller's console and process group.
DETACHED_PROCESS = 0x00000008
CREATE_NEW_PROCESS_GROUP = 0x00000200


def _err(message: str) -> None:
    sys.stderr.write(str(message) + "\n")


def _print_json(data: Any) -> None:
    sys.stdout.write(str(json.dumps(data, ensure_ascii=False, indent=2)) + "\n")


def _load_config() -> Config:
    return load_config()


# ------------------------------------------------------------------------ run
def _cmd_run(args: argparse.Namespace) -> int:
    run_app = importlib.import_module("whisper_transcriber.runtime").run_app

    return int(run_app(tray=args.tray, record=args.record, offline=args.offline))


# ------------------------------------------------------------------------ trigger
def run_command(*extra: str) -> list[str]:
    """``wt <extra>`` with the same interpreter (works without the script on PATH)."""
    return [sys.executable, "-m", "whisper_transcriber", *extra]


def spawn_detached(argv: Sequence[str], *, popen: Callable[..., Any] = subprocess.Popen) -> Any:
    kwargs: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
    }
    if sys.platform == "win32":
        kwargs["creationflags"] = DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True
    return popen(list(argv), **kwargs)


def _cmd_trigger(args: argparse.Namespace) -> int:
    _ipc_module = importlib.import_module("whisper_transcriber.ipc")
    AppNotRunning = _ipc_module.AppNotRunning
    send_action = _ipc_module.send_action
    resolve_paths = importlib.import_module("whisper_transcriber.paths").resolve_paths

    try:
        reply = send_action(args.action, paths=resolve_paths())
    except AppNotRunning as exc:
        if args.action == "dictate":
            spawn_detached(run_command("run", "--record"))
            reply = {"ok": True, "state": "STARTING", "started": True}
        else:
            if args.json:
                _print_json({"ok": False, "error": "not_running", "detail": str(exc)})
            else:
                _err(str(exc))
            return EXIT_NOT_RUNNING
    except (TimeoutError, EOFError, ValueError) as exc:
        if args.json:
            _print_json({"ok": False, "error": type(exc).__name__, "detail": str(exc)})
        else:
            _err(f"app did not respond: {exc}")
        return EXIT_NOT_RUNNING
    if args.json:
        _print_json(reply)
    elif not reply.get("ok", False):
        _err(f"error: {reply.get('error', 'unknown')}")
    elif reply.get("started"):
        sys.stdout.write("app started recording" + "\n")
    else:
        sys.stdout.write(str(reply.get("state", "ok")) + "\n")
    return EXIT_OK if reply.get("ok", False) else EXIT_USAGE


# ------------------------------------------------------------------------ config
def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int | float):
        return repr(value)
    if isinstance(value, list | tuple):
        return "[" + ", ".join(_toml_value(v) for v in value) + "]"
    return json.dumps(str(value), ensure_ascii=False)


def to_toml(data: Mapping[str, Any], prefix: str = "") -> str:
    """Serialize the effective config (only config types: str, int, float, bool, list)."""
    scalars = [(k, v) for k, v in data.items() if not isinstance(v, Mapping)]
    tables = [(k, v) for k, v in data.items() if isinstance(v, Mapping)]
    blocks: list[str] = []
    if scalars:
        header = [f"[{prefix}]"] if prefix else []
        blocks.append("\n".join(header + [f"{k} = {_toml_value(v)}" for k, v in scalars]))
    for key, value in tables:
        body = to_toml(value, f"{prefix}.{key}" if prefix else key)
        if body:
            blocks.append(body)
    return "\n\n".join(blocks)


CONFIG_SECTIONS = (
    "app",
    "audio",
    "stt",
    "output",
    "desktop",
    "llm",
    "ask",
    "tts",
    "history",
    "privacy",
    "hotkeys",
    "logging",
)


def _config_paths(cfg: Any) -> dict[str, str]:
    ipc_address = importlib.import_module("whisper_transcriber.ipc").ipc_address

    addr = ipc_address(cfg.paths, cfg.os_name)
    return {
        "config": str(cfg.paths.config_file),
        "data": str(cfg.paths.data_dir),
        "log": str(cfg.log_dir),
        "runtime": str(cfg.paths.runtime_dir),
        "ipc": addr.address,
        "glossary": str(cfg.glossary_file),
        "history": str(cfg.history_file),
        "voices": str(cfg.voices_dir),
    }


def _cmd_config(args: argparse.Namespace) -> int:
    init_config_file = importlib.import_module("whisper_transcriber.config").init_config_file
    resolve_paths = importlib.import_module("whisper_transcriber.paths").resolve_paths

    if args.action == "init":
        path = init_config_file(resolve_paths(), force=args.force)
        sys.stdout.write(str(f"config created at {path}") + "\n")
        return EXIT_OK
    cfg = _load_config()
    if args.action == "path":
        paths = _config_paths(cfg)
        if args.json:
            _print_json(paths)
        else:
            width = max(len(k) for k in paths)
            for key, value in paths.items():
                sys.stdout.write(str(f"{key:<{width}}  {value}") + "\n")
        return EXIT_OK
    data = {key: value for key, value in cfg.as_dict().items() if key in CONFIG_SECTIONS}
    if args.json:
        _print_json({"source": str(cfg.source) if cfg.source else None, **data})
    else:
        origin = cfg.source or "defaults (no config.toml)"
        sys.stdout.write(str(f"# effective config; source: {origin}") + "\n")
        sys.stdout.write(str(to_toml(data)) + "\n")
    return EXIT_OK


# ------------------------------------------------------------------------ logs
def tail_lines(path: Path, count: int) -> list[str]:
    if count <= 0:
        return []
    with path.open("rb") as fh:
        fh.seek(0, 2)
        size = fh.tell()
        block = 8192
        data = b""
        while size > 0 and data.count(b"\n") <= count:
            step = min(block, size)
            size -= step
            fh.seek(size)
            data = fh.read(step) + data
    lines = data.decode("utf-8", errors="replace").splitlines()
    return lines[-count:]


def _cmd_logs(args: argparse.Namespace) -> int:
    cfg = _load_config()
    log_file = cfg.log_dir / "app.log"
    if args.path:
        sys.stdout.write(str(log_file) + "\n")
        return EXIT_OK
    if not log_file.exists():
        _err(f"no log file yet at {log_file}")
        return EXIT_UNAVAILABLE
    for line in tail_lines(log_file, args.tail):
        sys.stdout.write(str(line) + "\n")
    return EXIT_OK


# ------------------------------------------------------------------------ history
def _history_clipboard(cfg: Any) -> Any:
    """OS clipboard (same backend as the app; [W] private, excluded from Win+V)."""
    select_backends = importlib.import_module("whisper_transcriber.desktop.factory").select_backends

    return select_backends(cfg).clipboard


def _cmd_history(args: argparse.Namespace) -> int:
    return cmd_history(args, cfg=_load_config(), clipboard_factory=_history_clipboard)


# ------------------------------------------------------------------------ glossary
def _glossary_counter(model: str, revision: str = "") -> tuple[Callable[[str], int], bool]:
    model_token_counter = importlib.import_module(
        "whisper_transcriber.stt.faster_whisper_stt"
    ).model_token_counter
    approximate_tokens = importlib.import_module(
        "whisper_transcriber.stt.glossary"
    ).approximate_tokens

    counter = model_token_counter(model, revision=revision)
    return (counter, True) if counter is not None else (approximate_tokens, False)


def _run_downloader(command: Sequence[str], *, timeout_s: int) -> int:
    return subprocess.run(  # noqa: S603 (validated downloader command, no shell)
        list(command), check=False, timeout=timeout_s
    ).returncode


def _cmd_tts(args: argparse.Namespace) -> int:
    module_installed = importlib.import_module(
        "whisper_transcriber.desktop.doctor"
    ).module_installed
    _piper_tts_module = importlib.import_module("whisper_transcriber.tts.piper_tts")
    download_command = _piper_tts_module.download_command
    voice_installed = _piper_tts_module.voice_installed

    cfg = _load_config()
    voice = args.voice or cfg.tts.voice
    voices_dir = cfg.voices_dir
    if voice_installed(voices_dir, voice) and not args.force:
        sys.stdout.write(str(f"voice {voice} already installed in {voices_dir}") + "\n")
        return EXIT_OK
    if cfg.privacy.offline:
        _err("offline mode (privacy.offline): voice download requires network")
        return EXIT_UNAVAILABLE
    if not module_installed("piper_tts"):
        _err("Piper not installed: run `uv sync --locked --extra tts`")
        return EXIT_UNAVAILABLE
    voices_dir.mkdir(parents=True, exist_ok=True)
    command = download_command(voice, voices_dir)
    if args.force:
        command.append("--force-redownload")
    sys.stdout.write(str(f"downloading {voice} to {voices_dir} …") + "\n")
    try:
        code = _run_downloader(command, timeout_s=cfg.tts.download_timeout_s)
    except subprocess.TimeoutExpired:
        _err(f"voice download timed out after {cfg.tts.download_timeout_s} seconds")
        return EXIT_UNAVAILABLE
    if code != 0 or not voice_installed(voices_dir, voice):
        _err(f"failed to download voice {voice} (exit code {code}); check name and network")
        return EXIT_UNAVAILABLE
    sys.stdout.write(str(f"voice {voice} installed") + "\n")
    return EXIT_OK


def _autostart_backend(os_name: str) -> Any:
    autostart_backend = importlib.import_module(
        "whisper_transcriber.desktop.autostart"
    ).autostart_backend

    return autostart_backend(os_name)


def _cmd_autostart(args: argparse.Namespace) -> int:
    _autostart_module = importlib.import_module("whisper_transcriber.desktop.autostart")
    AutostartError = _autostart_module.AutostartError
    autostart_command = _autostart_module.autostart_command
    describe = _autostart_module.describe

    cfg = _load_config()
    backend = _autostart_backend(cfg.os_name)
    try:
        if args.action == "enable":
            where = backend.enable(autostart_command(cfg.os_name))
            sys.stdout.write(str(f"autostart enabled: {where}") + "\n")
            return EXIT_OK
        if args.action == "disable":
            removed = backend.disable()
            sys.stdout.write(
                str("autostart disabled" if removed else "autostart was already disabled") + "\n"
            )
            return EXIT_OK
    except AutostartError as exc:
        _err(str(exc))
        return EXIT_USAGE
    except OSError as exc:
        _err(f"autostart: {exc}")
        return EXIT_UNAVAILABLE
    enabled = backend.status()
    info = describe(backend)
    if args.json:
        sys.stdout.write(
            str(json.dumps({"enabled": enabled, **info}, ensure_ascii=False, indent=2)) + "\n"
        )
    else:
        sys.stdout.write(str("enabled" if enabled else "disabled") + "\n")
        sys.stdout.write(str(f"  location: {info['location']}") + "\n")
        if info["command"]:
            sys.stdout.write(str(f"  command: {info['command']}") + "\n")
    return EXIT_OK


def _cmd_glossary(args: argparse.Namespace) -> int:
    EXAMPLE_GLOSSARY = importlib.import_module("whisper_transcriber.config").EXAMPLE_GLOSSARY
    check_glossary = importlib.import_module("whisper_transcriber.stt.glossary").check_glossary

    cfg = _load_config()
    path = Path(args.path) if args.path else cfg.glossary_file
    if not path.is_file():
        message = f"glossary not found: {path}"
        if args.json:
            _print_json({"ok": False, "error": "not_found", "path": str(path)})
        else:
            _err(f"{message}\ncreate from example: copy {EXAMPLE_GLOSSARY} to {path}")
        return EXIT_USAGE
    counter, exact = _glossary_counter(cfg.stt.model, cfg.stt.revision)
    report = check_glossary(path, cfg.stt.glossary_token_budget, counter, exact=exact)
    if args.json:
        _print_json({"ok": True, **report})
        return EXIT_OK
    approx = "" if exact else " (approximate: model tokenizer not cached)"
    sys.stdout.write(str(f"glossary: {report['path']}") + "\n")
    sys.stdout.write(str(f"terms: {report['terms']}  aliases: {report['aliases']}") + "\n")
    sys.stdout.write(str(f"tokens: {report['tokens']}/{report['budget']}{approx}") + "\n")
    sys.stdout.write(str(f"hotwords: {report['hotwords'] or '(none)'}") + "\n")
    for warning in report["warnings"]:
        sys.stdout.write(str(f"WARNING: {warning}") + "\n")
    return EXIT_OK


# ------------------------------------------------------------------------ doctor
def _cmd_doctor(args: argparse.Namespace) -> int:
    _doctor_module = importlib.import_module("whisper_transcriber.desktop.doctor")
    collect = _doctor_module.collect
    render = _doctor_module.render

    report = collect(_load_config())
    if args.json:
        _print_json(report)
    else:
        sys.stdout.write(str(render(report)) + "\n")
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    handlers: dict[str, Handler] = {
        "run": _cmd_run,
        "trigger": _cmd_trigger,
        "history": _cmd_history,
        "glossary": _cmd_glossary,
        "tts": _cmd_tts,
        "config": _cmd_config,
        "autostart": _cmd_autostart,
        "logs": _cmd_logs,
        "doctor": _cmd_doctor,
    }
    return build_cli_parser(handlers, TRIGGER_ACTIONS)


def _safe_console() -> None:
    # Windows cp1252 consoles must tolerate characters outside their encoding.
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            with contextlib.suppress(ValueError, OSError):
                reconfigure(errors="replace")


def main(argv: Sequence[str] | None = None) -> int:
    ConfigError = importlib.import_module("whisper_transcriber.config").ConfigError

    _safe_console()
    parser = build_parser()
    args = parser.parse_args(argv)
    handler: Handler = args.handler
    try:
        return handler(args)
    except ConfigError as exc:
        _err(f"configuration error: {exc}")
        return EXIT_USAGE
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
