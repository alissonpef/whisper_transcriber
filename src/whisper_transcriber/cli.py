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
from datetime import datetime
from pathlib import Path
from typing import Any

from whisper_transcriber import __version__
from whisper_transcriber.config import Config, load_config
from whisper_transcriber.history.store import HistoryError, SQLiteHistoryStore, open_store

EXIT_OK = 0
EXIT_USAGE = 1
EXIT_NOT_RUNNING = 2
EXIT_UNAVAILABLE = 3

TRIGGER_ACTIONS = ("dictate", "ask", "ask-clipboard", "cancel", "show", "ping")

Handler = Callable[[argparse.Namespace], int]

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


def _local_time(created_at: str) -> str:

    try:
        moment = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
    except ValueError:
        return created_at
    return moment.astimezone().strftime("%Y-%m-%d %H:%M")


def _one_line(text: str, width: int = 90) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= width else flat[: width - 1] + "…"


def _print_entries(rows: list[tuple[Any, str]], as_json: bool, *, with_snippet: bool) -> None:
    if as_json:
        data = []
        for entry, snippet in rows:
            item = entry.as_dict()
            if with_snippet:
                item["snippet"] = snippet
            data.append(item)
        _print_json(data)
        return
    for entry, snippet in rows:
        shown = snippet if with_snippet else entry.text
        sys.stdout.write(
            str(
                f"#{entry.id:<5} {_local_time(entry.created_at)}"
                f"  {entry.kind:<10}"
                f" {_one_line(shown)}"
            )
            + "\n"
        )
    sys.stdout.write(str(f"{len(rows)} result{('s' if len(rows) != 1 else '')}") + "\n")


def _cmd_history(args: argparse.Namespace) -> int:
    cfg = _load_config()
    if not cfg.history_file.exists():
        return _empty_history(args)
    try:
        store = open_store(cfg)
    except HistoryError as exc:
        _err(str(exc))
        return EXIT_UNAVAILABLE
    with store:
        return _run_history_command(args, cfg, store)


def _empty_history(args: argparse.Namespace) -> int:
    # Reading history must not create a database.
    if args.history_command in ("list", "search"):
        _print_entries([], args.json, with_snippet=args.history_command == "search")
        return EXIT_OK
    if args.history_command == "purge":
        sys.stdout.write("history is empty\n")
        return EXIT_OK
    _err("history is empty")
    return EXIT_USAGE


def _run_history_command(args: argparse.Namespace, cfg: Config, store: SQLiteHistoryStore) -> int:
    match args.history_command:
        case "list":
            rows = [(entry, entry.text) for entry in store.recent(args.limit, args.kind)]
            _print_entries(rows, args.json, with_snippet=False)
        case "search":
            found = store.search_with_snippets(args.query, args.limit, args.kind)
            _print_entries(found, args.json, with_snippet=True)
        case "show" | "copy":
            return _read_history_entry(args, cfg, store)
        case "delete":
            if not store.delete(args.id):
                _err(f"entry not found: {args.id}")
                return EXIT_USAGE
            sys.stdout.write(f"#{args.id} deleted\n")
        case "purge":
            return _purge_history(args, store)
    return EXIT_OK


def _read_history_entry(args: argparse.Namespace, cfg: Config, store: SQLiteHistoryStore) -> int:
    ref = args.id
    entry = store.last() if ref == "last" else store.get(int(ref)) if ref.isdigit() else None
    if entry is None:
        _err(f"entry not found: {ref}")
        return EXIT_USAGE
    if args.history_command == "show":
        if args.json:
            _print_json(entry.as_dict())
        else:
            for key, value in entry.as_dict().items():
                if value not in (None, ""):
                    sys.stdout.write(f"{key}: {value}\n")
        return EXIT_OK
    text = entry.answer if args.answer else entry.text
    if not text:
        _err(f"entry #{entry.id} has no answer")
        return EXIT_USAGE
    if not _history_clipboard(cfg).write(text):
        _err("could not write to clipboard")
        return EXIT_UNAVAILABLE
    sys.stdout.write(f"#{entry.id} copied ({len(text)} chars)\n")
    return EXIT_OK


def _purge_history(args: argparse.Namespace, store: SQLiteHistoryStore) -> int:
    scope = "all history" if args.all else f"entries older than {args.older_than} days"
    if not args.yes:
        if not sys.stdin.isatty():
            _err(f"confirm with --yes to delete {scope}")
            return EXIT_USAGE
        answer = input(f"Delete {scope}? [y/N] ").strip().lower()
        if answer not in ("s", "sim", "y", "yes"):
            sys.stdout.write("nothing deleted\n")
            return EXIT_OK
    removed = store.purge(None if args.all else args.older_than)
    noun = "entry" if removed == 1 else "entries"
    sys.stdout.write(f"{removed} {noun} deleted\n")
    return EXIT_OK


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


# ------------------------------------------------------------------------ parser
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="wt",
        description="whisper_transcriber: local-first voice dictation and assistant.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")
    sub.required = True

    run = sub.add_parser("run", help="start the app (popup + hotkeys + IPC)")
    run.add_argument("--tray", action="store_true", help="start hidden in the system tray")
    run.add_argument("--record", action="store_true", help="start recording on launch")
    run.add_argument("--offline", action="store_true", help="disable all network access")
    run.set_defaults(handler=_cmd_run)

    trigger = sub.add_parser("trigger", help="send an action to the running app (IPC)")
    trigger.add_argument("action", choices=TRIGGER_ACTIONS)
    trigger.add_argument("--json", action="store_true")
    trigger.set_defaults(handler=_cmd_trigger)

    _history_parser(sub.add_parser("history", help="local dictation and question history"))
    _settings_parsers(sub)
    return parser


def _history_parser(history: argparse.ArgumentParser) -> None:
    hsub = history.add_subparsers(dest="history_command", metavar="ACTION")
    hsub.required = True
    kinds = ("dictation", "question")
    h_list = hsub.add_parser("list", help="most recent entries")
    h_search = hsub.add_parser("search", help="search (accent-insensitive)")
    h_search.add_argument("query")
    for p in (h_list, h_search):
        p.add_argument("--limit", type=int, default=20)
        p.add_argument("--kind", choices=kinds)
        p.add_argument("--json", action="store_true")
    h_show = hsub.add_parser("show", help="show a full entry")
    h_show.add_argument("id", help="ID or 'last'")
    h_show.add_argument("--json", action="store_true")
    h_copy = hsub.add_parser("copy", help="copy text (or answer) to clipboard")
    h_copy.add_argument("id", help="ID or 'last'")
    h_copy.add_argument("--answer", action="store_true", help="copy the answer (questions)")
    h_delete = hsub.add_parser("delete", help="delete an entry")
    h_delete.add_argument("id", type=int)
    h_purge = hsub.add_parser("purge", help="delete old entries or all history")
    scope = h_purge.add_mutually_exclusive_group(required=True)
    scope.add_argument("--older-than", type=int, metavar="DAYS")
    scope.add_argument("--all", action="store_true")
    h_purge.add_argument("--yes", action="store_true", help="skip confirmation prompt")
    history.set_defaults(handler=_cmd_history)


def _settings_parsers(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    glossary = sub.add_parser("glossary", help="hotwords.txt glossary")
    glossary_sub = glossary.add_subparsers(dest="glossary_command", metavar="ACTION")
    glossary_sub.required = True
    check = glossary_sub.add_parser("check", help="validate terms, aliases, and token budget")
    check.add_argument("--path", help="file path (default: hotwords.txt from config)")
    check.add_argument("--json", action="store_true")
    check.set_defaults(handler=_cmd_glossary)

    tts = sub.add_parser("tts", help="Piper voices")
    tts_sub = tts.add_subparsers(dest="tts_command", metavar="ACTION")
    tts_sub.required = True
    download = tts_sub.add_parser("download", help="download voice to {data_dir}/voices")
    download.add_argument("voice", nargs="?", help="e.g. pt_BR-faber-medium (default: config)")
    download.add_argument("--force", action="store_true", help="re-download even if present")
    download.set_defaults(handler=_cmd_tts)

    config = sub.add_parser("config", help="config.toml: init | show | path")
    config.add_argument("action", choices=("init", "show", "path"))
    config.add_argument("--force", action="store_true", help="init: overwrite existing file")
    config.add_argument("--json", action="store_true")
    config.set_defaults(handler=_cmd_config)

    autostart = sub.add_parser("autostart", help="launch on login: enable | disable | status")
    autostart.add_argument("action", choices=("enable", "disable", "status"))
    autostart.add_argument("--json", action="store_true", help="status: JSON output")
    autostart.set_defaults(handler=_cmd_autostart)

    logs = sub.add_parser("logs", help="show app.log")
    logs.add_argument("--tail", type=int, default=50)
    logs.add_argument("--path", action="store_true")
    logs.set_defaults(handler=_cmd_logs)

    doctor = sub.add_parser("doctor", help="diagnose OS, backends, and models")
    doctor.add_argument("--json", action="store_true")
    doctor.set_defaults(handler=_cmd_doctor)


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
