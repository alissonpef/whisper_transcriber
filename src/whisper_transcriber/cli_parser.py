"""Argument parser construction for the ``wt`` CLI."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence

from whisper_transcriber import __version__

Handler = Callable[[argparse.Namespace], int]


def build_cli_parser(
    handlers: Mapping[str, Handler], trigger_actions: Sequence[str]
) -> argparse.ArgumentParser:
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
    run.set_defaults(handler=handlers["run"])

    trigger = sub.add_parser("trigger", help="send an action to the running app (IPC)")
    trigger.add_argument("action", choices=trigger_actions)
    trigger.add_argument("--json", action="store_true")
    trigger.set_defaults(handler=handlers["trigger"])

    _history_parser(
        sub.add_parser("history", help="local dictation and question history"), handlers
    )
    _settings_parsers(sub, handlers)
    return parser


def _history_parser(history: argparse.ArgumentParser, handlers: Mapping[str, Handler]) -> None:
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
    history.set_defaults(handler=handlers["history"])


def _settings_parsers(
    sub: argparse._SubParsersAction[argparse.ArgumentParser], handlers: Mapping[str, Handler]
) -> None:
    glossary = sub.add_parser("glossary", help="hotwords.txt glossary")
    glossary_sub = glossary.add_subparsers(dest="glossary_command", metavar="ACTION")
    glossary_sub.required = True
    check = glossary_sub.add_parser("check", help="validate terms, aliases, and token budget")
    check.add_argument("--path", help="file path (default: hotwords.txt from config)")
    check.add_argument("--json", action="store_true")
    check.set_defaults(handler=handlers["glossary"])

    tts = sub.add_parser("tts", help="Piper voices")
    tts_sub = tts.add_subparsers(dest="tts_command", metavar="ACTION")
    tts_sub.required = True
    download = tts_sub.add_parser("download", help="download voice to {data_dir}/voices")
    download.add_argument("voice", nargs="?", help="e.g. pt_BR-faber-medium (default: config)")
    download.add_argument("--force", action="store_true", help="re-download even if present")
    download.set_defaults(handler=handlers["tts"])

    config = sub.add_parser("config", help="config.toml: init | show | path")
    config.add_argument("action", choices=("init", "show", "path"))
    config.add_argument("--force", action="store_true", help="init: overwrite existing file")
    config.add_argument("--json", action="store_true")
    config.set_defaults(handler=handlers["config"])

    autostart = sub.add_parser("autostart", help="launch on login: enable | disable | status")
    autostart.add_argument("action", choices=("enable", "disable", "status"))
    autostart.add_argument("--json", action="store_true", help="status: JSON output")
    autostart.set_defaults(handler=handlers["autostart"])

    logs = sub.add_parser("logs", help="show app.log")
    logs.add_argument("--tail", type=int, default=50)
    logs.add_argument("--path", action="store_true")
    logs.set_defaults(handler=handlers["logs"])

    doctor = sub.add_parser("doctor", help="diagnose OS, backends, and models")
    doctor.add_argument("--json", action="store_true")
    doctor.set_defaults(handler=handlers["doctor"])
