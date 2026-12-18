"""Local history (RF-23, RF-26; Section 5.9)."""

from __future__ import annotations

import os
import sqlite3
import threading
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from whisper_transcriber.config import HistorySection
from whisper_transcriber.history.store import (
    SCHEMA_VERSION,
    HistoryEntry,
    HistoryError,
    SQLiteHistoryStore,
    fts5_available,
    fts_query,
)

NOW = datetime(2026, 12, 13, 12, 0, tzinfo=UTC)


def dictation(text: str, created_at: str = "", **kw: object) -> HistoryEntry:
    fields = {"stt_model": "small", "device": "cuda", "audio_secs": 2.5, **kw}
    return HistoryEntry(None, created_at, "dictation", text, **fields)  # type: ignore[arg-type]


@pytest.fixture
def store(tmp_path: Path) -> Iterator[SQLiteHistoryStore]:
    with SQLiteHistoryStore(tmp_path / "history.sqlite3", clock=lambda: NOW) as s:
        yield s


@pytest.fixture
def like_store(tmp_path: Path) -> Iterator[SQLiteHistoryStore]:
    with SQLiteHistoryStore(tmp_path / "like.sqlite3", use_fts=False, clock=lambda: NOW) as s:
        yield s


def test_add_and_get_roundtrip(store: SQLiteHistoryStore) -> None:
    question = HistoryEntry(
        None,
        "",
        "question",
        "what does this error mean?",
        raw_text="what does this error mean",
        answer="It is a connection timeout.",
        context_excerpt="x" * 900,
        backend="local",
        stt_model="small",
        device="cpu",
        audio_secs=1.75,
        latency_ms=812,
        pinned=True,
    )
    entry_id = store.add(question)
    assert entry_id is not None
    got = store.get(entry_id)
    assert got is not None
    assert got.id == entry_id
    assert got.created_at == "2026-12-13T12:00:00.000Z"
    assert got.answer == "It is a connection timeout."
    assert got.context_excerpt == "x" * 500  # ≤ 500 chars
    assert (got.backend, got.latency_ms, got.pinned, got.audio_secs) == ("local", 812, True, 1.75)
    assert got.raw_text == "what does this error mean"
    assert store.get(entry_id + 99) is None
    assert store.schema_version == SCHEMA_VERSION


def test_recent_orders_newest_first_and_filters_kind(store: SQLiteHistoryStore) -> None:
    a = store.add(dictation("first", created_at="2026-12-10T10:00:00.000Z"))
    b = store.add(dictation("second", created_at="2026-12-11T10:00:00.000Z"))
    q = store.add(HistoryEntry(None, "2026-12-12T10:00:00.000Z", "question", "question"))
    assert [e.id for e in store.recent()] == [q, b, a]
    assert [e.id for e in store.recent(kind="dictation")] == [b, a]
    assert [e.id for e in store.recent(limit=1)] == [q]
    assert store.last("dictation") is not None and store.last("dictation").id == b  # type: ignore[union-attr]


def test_fts_search_ignores_accents(store: SQLiteHistoryStore) -> None:
    if not fts5_available():
        pytest.fail("this Python's SQLite does not have FTS5 (CI must have it)")
    assert store.mode == "fts5"
    hit = store.add(dictation("the Kubernetes pod restarted while opening the café"))
    store.add(dictation("merge the branch"))
    results = store.search_with_snippets("cafe")
    assert [e.id for e, _ in results] == [hit]
    assert "[café]" in results[0][1]
    assert [e.id for e in store.search("KUBERNÉTES rest")] == [hit]  # prefixo + caixa


def test_search_sanitizes_fts_syntax(store: SQLiteHistoryStore) -> None:
    hit = store.add(dictation('error "fatal": git-lfs NOT found -v (AND) col:umn'))
    for query in ('"fatal"', "git-lfs", "col:umn", "NOT", "-v", "(AND)", 'a"b', "*", "NEAR("):
        store.search(query)  # nenhuma query levanta erro de sintaxe do MATCH
    assert [e.id for e in store.search("git-lfs")] == [hit]
    assert [e.id for e in store.search('"fatal":')] == [hit]
    assert fts_query('a"b c') == '"a""b"* "c"*'
    assert fts_query("   ") == ""
    assert [e.id for e in store.search("   ")] == [hit]  # busca vazia = recentes


def test_like_fallback_when_no_fts5(like_store: SQLiteHistoryStore) -> None:
    assert like_store.mode == "like"
    hit = like_store.add(dictation("Redis cache with 50% café"))
    like_store.add(dictation("something else"))
    assert [e.id for e in like_store.search("CAFE redis")] == [hit]  # acento e caixa
    assert [e.id for e in like_store.search("50%")] == [hit]
    assert like_store.search("5_%") == []  # curingas do LIKE escapados
    assert like_store.delete(hit) is True
    assert like_store.search("cafe") == []


def test_like_matches_literal_terms_across_question_and_answer(
    like_store: SQLiteHistoryStore,
) -> None:
    match = like_store.add(
        HistoryEntry(None, "2026-12-12T10:00:00.000Z", "question", "Cafe\u0301", answer="50% cache")
    )
    like_store.add(dictation("Cafe cache with 50 percent"))
    assert [entry.id for entry in like_store.search("café 50%", kind="question")] == [match]
    assert not like_store.search("café 50_", kind="question")
    assert not like_store.search("café 50%", kind="dictation")


def test_reopen_without_fts_then_with_fts_reindexes(tmp_path: Path) -> None:
    path = tmp_path / "h.sqlite3"
    with SQLiteHistoryStore(path) as s:
        s.add(dictation("first record"))
    with SQLiteHistoryStore(path, use_fts=False) as s:  # SQLite sem FTS5 abre o mesmo banco
        s.add(dictation("saved without fts"))
        assert len(s.search("saved")) == 1
    with SQLiteHistoryStore(path) as s:  # FTS5 de volta: reconstrói o índice
        assert [e.text for e in s.search("saved")] == ["saved without fts"]
        assert [e.text for e in s.search("first")] == ["first record"]


def test_history_disabled_writes_nothing(tmp_path: Path) -> None:
    with SQLiteHistoryStore(tmp_path / "h.sqlite3", settings=HistorySection(enabled=False)) as s:
        assert s.add(dictation("secret")) is None
        assert s.count() == 0


def test_incognito_session_writes_nothing(store: SQLiteHistoryStore) -> None:
    store.incognito = True
    assert store.add(dictation("not saved")) is None
    assert store.count() == 0
    store.incognito = False
    assert store.add(dictation("saved")) is not None
    assert store.count() == 1


def test_privacy_options_drop_raw_and_context(tmp_path: Path) -> None:
    with SQLiteHistoryStore(
        tmp_path / "h.sqlite3",
        settings=HistorySection(store_raw_text=False, store_context_excerpt=False),
    ) as s:
        entry_id = s.add(
            HistoryEntry(None, "", "question", "q", raw_text="raw", context_excerpt="clip")
        )
        got = s.get(entry_id)  # type: ignore[arg-type]
        assert got is not None and got.raw_text is None and got.context_excerpt is None


def test_purge_older_than(store: SQLiteHistoryStore) -> None:
    old = (NOW - timedelta(days=40)).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    recent = (NOW - timedelta(days=2)).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    store.add(dictation("old", created_at=old))
    pinned = store.add(dictation("old pinned", created_at=old, pinned=True))
    keep = store.add(dictation("new", created_at=recent))
    assert store.purge(30) == 1
    assert {e.id for e in store.recent()} == {pinned, keep}
    assert store.search("old") and store.search("old")[0].id == pinned  # índice coerente


def test_retention_days_purges_on_open(tmp_path: Path) -> None:
    path = tmp_path / "h.sqlite3"
    with SQLiteHistoryStore(path, clock=lambda: NOW) as s:
        s.add(dictation("old", created_at="2026-01-01T00:00:00.000Z"))
        s.add(dictation("today"))
    with SQLiteHistoryStore(
        path, settings=HistorySection(retention_days=30), clock=lambda: NOW
    ) as s:
        assert [e.text for e in s.recent()] == ["today"]


def test_purge_all_vacuums(tmp_path: Path) -> None:
    path = tmp_path / "h.sqlite3"
    with SQLiteHistoryStore(path) as s:
        for i in range(400):
            s.add(dictation(f"dictation number {i} " + "long text " * 40))
        s._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        size_before = path.stat().st_size
        assert s.purge(None) == 400
        s._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        assert s.count() == 0
        assert s.search("dictation") == []
        assert s._conn.execute("PRAGMA freelist_count").fetchone()[0] == 0  # VACUUM rodou
        assert path.stat().st_size < size_before / 4


def test_newer_schema_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "h.sqlite3"
    conn = sqlite3.connect(path)
    conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1}")
    conn.close()
    with pytest.raises(HistoryError, match="newer version"):
        SQLiteHistoryStore(path)


@pytest.mark.skipif(os.name != "posix", reason="POSIX permissions")
def test_db_file_is_private(store: SQLiteHistoryStore) -> None:
    assert store.path.stat().st_mode & 0o777 == 0o600


def test_thread_safe_writes(store: SQLiteHistoryStore) -> None:

    def worker(n: int) -> None:
        for i in range(25):
            store.add(dictation(f"t{n} item {i}"))

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert store.count() == 100


def test_corrupted_db_raises_history_error(tmp_path: Path) -> None:
    # regressão: arquivo que não é SQLite vazava sqlite3.DatabaseError e derrubava o app
    path = tmp_path / "history.sqlite3"
    path.write_bytes(b"this is not a sqlite db" * 100)
    with pytest.raises(HistoryError, match="unreadable"):
        SQLiteHistoryStore(path)
    path.unlink()  # a conexão foi fechada: no Windows o arquivo não fica preso
