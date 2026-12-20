"""History subcommand handlers for :mod:`whisper_transcriber.cli`."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from datetime import datetime
from typing import Any

from whisper_transcriber.config import Config
from whisper_transcriber.history.store import HistoryError, SQLiteHistoryStore, open_store

EXIT_OK = 0
EXIT_USAGE = 1
EXIT_UNAVAILABLE = 3


def _err(message: str) -> None:
    sys.stderr.write(str(message) + "\n")


def _print_json(data: Any) -> None:
    sys.stdout.write(str(json.dumps(data, ensure_ascii=False, indent=2)) + "\n")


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


def _read_history_entry(
    args: argparse.Namespace,
    cfg: Config,
    store: SQLiteHistoryStore,
    clipboard_factory: Callable[[Config], Any],
) -> int:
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
    if not clipboard_factory(cfg).write(text):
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


def cmd_history(
    args: argparse.Namespace,
    *,
    cfg: Config,
    clipboard_factory: Callable[[Config], Any],
) -> int:
    if not cfg.history_file.exists():
        return _empty_history(args)
    try:
        store = open_store(cfg)
    except HistoryError as exc:
        _err(str(exc))
        return EXIT_UNAVAILABLE
    with store:
        match args.history_command:
            case "list":
                rows = [(entry, entry.text) for entry in store.recent(args.limit, args.kind)]
                _print_entries(rows, args.json, with_snippet=False)
            case "search":
                found = store.search_with_snippets(args.query, args.limit, args.kind)
                _print_entries(found, args.json, with_snippet=True)
            case "show" | "copy":
                return _read_history_entry(args, cfg, store, clipboard_factory)
            case "delete":
                if not store.delete(args.id):
                    _err(f"entry not found: {args.id}")
                    return EXIT_USAGE
                sys.stdout.write(f"#{args.id} deleted\n")
            case "purge":
                return _purge_history(args, store)
    return EXIT_OK
