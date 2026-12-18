"""Local history in SQLite (RF-23, RF-26; Section 5.9).

- ``fts5`` mode (default): accent-insensitive search with ``unicode61 remove_diacritics 2``,
  ordered by ``bm25``; user queries are sanitized (each token becomes ``"token"*``).
- ``like`` mode (SQLite without FTS5): ``LIKE`` over folded text (lowercase, no accents)
  via a function registered on the connection, keeping search accent-insensitive.
- ``enabled=False`` or incognito: ``add`` writes nothing and returns ``None``.
- Single locked connection: writes from worker threads and reads on the UI thread.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import sqlite3
import threading
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal, Protocol
from unicodedata import combining, normalize

from whisper_transcriber.config import HistorySection
from whisper_transcriber.logging_setup import get_logger

log = get_logger("history")

SCHEMA_VERSION = 1
SCHEMA_PATH = Path(__file__).with_name("schema.sql")
CONTEXT_MAX_CHARS = 500
FTS_TRIGGERS = ("entries_ai", "entries_ad", "entries_au")
SearchMode = Literal["fts5", "like"]
Kind = Literal["dictation", "question"]


class HistoryError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class HistoryEntry:
    id: int | None
    created_at: str  # ISO-8601 UTC
    kind: Kind
    text: str
    raw_text: str | None = None
    answer: str | None = None
    context_excerpt: str | None = None  # ≤ 500 chars do clipboard usado
    backend: Literal["local", "gemini"] | None = None
    stt_model: str = ""
    device: str = ""
    audio_secs: float = 0.0
    latency_ms: int | None = None
    pinned: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in self.__slots__}


class HistoryStore(Protocol):
    incognito: bool  # RF-26: disable recording for this session.

    def add(self, entry: HistoryEntry) -> int | None: ...
    def get(self, entry_id: int) -> HistoryEntry | None: ...
    def recent(self, limit: int = 50, kind: str | None = None) -> list[HistoryEntry]: ...
    def search(
        self, query: str, limit: int = 50, kind: str | None = None
    ) -> list[HistoryEntry]: ...
    def delete(self, entry_id: int) -> bool: ...
    def purge(self, older_than_days: int | None) -> int: ...


def fts5_available(conn: sqlite3.Connection | None = None) -> bool:
    """Startup probe (Section 5.9): ``CREATE VIRTUAL TABLE temp.__fts5_probe USING fts5(x)``."""
    own = conn is None
    conn = conn or sqlite3.connect(":memory:")
    try:
        conn.execute("CREATE VIRTUAL TABLE temp.__fts5_probe USING fts5(x)")
        conn.execute("DROP TABLE temp.__fts5_probe")
    except sqlite3.Error:
        return False
    else:
        return True
    finally:
        if own:
            conn.close()


def fts_query(query: str) -> str:
    """Sanitize search query: each token becomes ``"token"*`` (implicit AND); no FTS syntax."""
    tokens = query.split()
    return " ".join('"' + token.replace('"', '""') + '"*' for token in tokens)


def _search_text(text: str) -> str:
    """Normalize full text for substring matching, where offsets are unused."""
    lowered = text.lower()
    if lowered.isascii():
        return lowered
    return "".join(char for char in normalize("NFD", lowered) if not combining(char))


def _matches_folded(text: str, answer: str | None, wanted: str) -> bool:
    """Match literal terms across text and answer, normalizing each field once."""
    tokens: list[str] = json.loads(wanted)
    searchable_text = _search_text(text)
    searchable_answer = _search_text(answer) if answer else ""
    return all(token in searchable_text or token in searchable_answer for token in tokens)


def _schema_script(with_fts: bool) -> str:
    script = SCHEMA_PATH.read_text(encoding="utf-8")
    if not with_fts:
        script = re.sub(r"-- fts5:begin.*?-- fts5:end", "", script, flags=re.DOTALL)
    return script


def _iso(moment: datetime) -> str:
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


# Future MIGRATIONS[n] entries upgrade a database from version n to n + 1.
MIGRATIONS: dict[int, Callable[[sqlite3.Connection], None]] = {}


class SQLiteHistoryStore:
    def __init__(
        self,
        path: Path,
        *,
        settings: HistorySection | None = None,
        use_fts: bool | None = None,  # None enables auto-detection.
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.path = Path(path)
        settings = settings or HistorySection()
        self.enabled = settings.enabled
        self.store_raw_text = settings.store_raw_text
        self.store_context_excerpt = settings.store_context_excerpt
        self.retention_days = settings.retention_days
        self.incognito = False  # RF-26: session-only tray toggle, never persisted.
        self._clock = clock or (lambda: datetime.now(UTC))
        self._lock = threading.RLock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.create_function("wt_matches", 3, _matches_folded, deterministic=True)
        if os.name == "posix":  # History contains user dictation.
            self.path.chmod(0o600)
        probe = fts5_available(self._conn) if use_fts is None else use_fts
        self.mode: SearchMode = "fts5" if probe else "like"
        try:
            self._open_schema()
        except HistoryError:
            self._conn.close()
            raise
        except sqlite3.DatabaseError as exc:
            self._conn.close()
            raise HistoryError(
                f"unreadable history ({exc}); move or delete {self.path} to start fresh"
            ) from exc
        if settings.retention_days > 0:
            removed = self.purge(settings.retention_days)
            if removed:
                log.info("history: removed %d expired entries", removed)

    def _open_schema(self) -> None:
        with self._lock:
            version = self._conn.execute("PRAGMA user_version").fetchone()[0]
            if version > SCHEMA_VERSION:
                raise HistoryError(
                    f"history created by a newer version (schema {version}); "
                    "update whisper-transcriber"
                )
            for current in range(max(version, 1), SCHEMA_VERSION):
                log.info("history: migrating schema %d -> %d", current, current + 1)
                MIGRATIONS[current](self._conn)
            had_triggers = self._triggers_present()
            if self.mode == "like" and had_triggers:
                # FTS triggers cannot run if this SQLite build lacks FTS5.
                for name in FTS_TRIGGERS:
                    self._conn.execute(f"DROP TRIGGER IF EXISTS {name}")
            self._conn.executescript(_schema_script(self.mode == "fts5"))
            if self.mode == "fts5" and version > 0 and not had_triggers:
                # Rebuild the index when FTS5 becomes available again.
                self._conn.execute("INSERT INTO entries_fts(entries_fts) VALUES('rebuild')")

    def _triggers_present(self) -> bool:
        rows = self._conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'trigger' AND name IN (?, ?, ?)",
            FTS_TRIGGERS,
        ).fetchall()
        return len(rows) == len(FTS_TRIGGERS)

    @property
    def schema_version(self) -> int:
        with self._lock:
            return int(self._conn.execute("PRAGMA user_version").fetchone()[0])

    @property
    def recording(self) -> bool:
        return self.enabled and not self.incognito

    def add(self, entry: HistoryEntry) -> int | None:
        if not self.recording:
            return None
        if not self.store_raw_text:
            entry = replace(entry, raw_text=None)
        excerpt = entry.context_excerpt if self.store_context_excerpt else None
        if excerpt is not None:
            excerpt = excerpt[:CONTEXT_MAX_CHARS]
        created = entry.created_at or _iso(self._clock())
        with self._lock:
            cursor = self._conn.execute(
                "INSERT INTO entries (created_at, kind, text, raw_text, answer, context_excerpt,"
                " backend, stt_model, device, audio_secs, latency_ms, pinned)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    created,
                    entry.kind,
                    entry.text,
                    entry.raw_text,
                    entry.answer,
                    excerpt,
                    entry.backend,
                    entry.stt_model,
                    entry.device,
                    float(entry.audio_secs),
                    entry.latency_ms,
                    int(entry.pinned),
                ),
            )
            return int(cursor.lastrowid or 0) or None

    def delete(self, entry_id: int) -> bool:
        with self._lock:
            return self._conn.execute("DELETE FROM entries WHERE id = ?", (entry_id,)).rowcount > 0

    def purge(self, older_than_days: int | None) -> int:
        """``None`` deletes all entries (including pinned), rebuilds the index, and runs
        ``VACUUM`` (data is removed from disk). With ``N`` days, removes older unpinned entries."""
        with self._lock:
            if older_than_days is None:
                removed = self._conn.execute("DELETE FROM entries").rowcount
                if self.mode == "fts5":
                    self._conn.execute("INSERT INTO entries_fts(entries_fts) VALUES('rebuild')")
                self._conn.execute("VACUUM")
                return removed
            cutoff = _iso(self._clock() - timedelta(days=older_than_days))
            return self._conn.execute(
                "DELETE FROM entries WHERE created_at < ? AND pinned = 0", (cutoff,)
            ).rowcount

    def get(self, entry_id: int) -> HistoryEntry | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM entries WHERE id = ?", (entry_id,)).fetchone()
        return _entry(row) if row else None

    def last(self, kind: str | None = None) -> HistoryEntry | None:
        entries = self.recent(1, kind)
        return entries[0] if entries else None

    def recent(self, limit: int = 50, kind: str | None = None) -> list[HistoryEntry]:
        if kind:
            sql = "SELECT * FROM entries WHERE kind = ? ORDER BY created_at DESC, id DESC LIMIT ?"
            params: tuple[str | int, ...] = (kind, limit)
        else:
            sql = "SELECT * FROM entries ORDER BY created_at DESC, id DESC LIMIT ?"
            params = (limit,)
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [_entry(row) for row in rows]

    def search(self, query: str, limit: int = 50, kind: str | None = None) -> list[HistoryEntry]:
        return [entry for entry, _snippet in self.search_with_snippets(query, limit, kind)]

    def search_with_snippets(
        self, query: str, limit: int = 50, kind: str | None = None
    ) -> list[tuple[HistoryEntry, str]]:
        """Like ``search``, returning the matching snippet (terms wrapped in ``[`` and ``]``)."""
        if not query.split():
            return [(entry, entry.text) for entry in self.recent(limit, kind)]
        if self.mode == "fts5":
            return self._search_fts(query, limit, kind)
        return self._search_like(query, limit, kind)

    def _search_fts(
        self, query: str, limit: int, kind: str | None
    ) -> list[tuple[HistoryEntry, str]]:
        sql = (
            "SELECT e.*, snippet(entries_fts, -1, '[', ']', '…', 12) AS snip "
            "FROM entries_fts JOIN entries e ON e.id = entries_fts.rowid "
            "WHERE entries_fts MATCH ?"
        )
        params: list[Any] = [fts_query(query)]
        if kind:
            sql += " AND e.kind = ?"
            params.append(kind)
        sql += " ORDER BY bm25(entries_fts) LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [(_entry(row), row["snip"]) for row in rows]

    def _search_like(
        self, query: str, limit: int, kind: str | None
    ) -> list[tuple[HistoryEntry, str]]:
        tokens = json.dumps([_search_text(word) for word in query.split()])
        if kind:
            sql = (
                "SELECT * FROM entries WHERE kind = ? AND wt_matches(text, answer, ?) "
                "ORDER BY created_at DESC, id DESC LIMIT ?"
            )
            params: tuple[str | int, ...] = (kind, tokens, limit)
        else:
            sql = (
                "SELECT * FROM entries WHERE wt_matches(text, answer, ?) "
                "ORDER BY created_at DESC, id DESC LIMIT ?"
            )
            params = (tokens, limit)
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [(_entry(row), row["text"]) for row in rows]

    def count(self) -> int:
        with self._lock:
            return int(self._conn.execute("SELECT count(*) FROM entries").fetchone()[0])

    def close(self) -> None:
        with self._lock, contextlib.suppress(sqlite3.Error):
            self._conn.close()

    def __enter__(self) -> SQLiteHistoryStore:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def _entry(row: sqlite3.Row) -> HistoryEntry:
    return HistoryEntry(
        id=row["id"],
        created_at=row["created_at"],
        kind=row["kind"],
        text=row["text"],
        raw_text=row["raw_text"],
        answer=row["answer"],
        context_excerpt=row["context_excerpt"],
        backend=row["backend"],
        stt_model=row["stt_model"],
        device=row["device"],
        audio_secs=row["audio_secs"],
        latency_ms=row["latency_ms"],
        pinned=bool(row["pinned"]),
    )


def open_store(cfg: Any) -> SQLiteHistoryStore:
    """Open store according to ``[history]`` config."""
    return SQLiteHistoryStore(cfg.history_file, settings=cfg.history)
