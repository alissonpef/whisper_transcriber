"""History window logic, without Tk (RF-25)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from whisper_transcriber.history.store import HistoryEntry, SQLiteHistoryStore
from whisper_transcriber.ui.history_window import (
    DEBOUNCE_MS,
    LIST_LIMIT,
    HistoryBrowser,
    local_time,
    preview,
)


class Scheduler:
    """Manual ``after``/``after_cancel``: the test decides when time passes."""

    def __init__(self) -> None:
        self.jobs: dict[int, tuple[int, Any]] = {}
        self.next_id = 0
        self.cancelled = 0

    def after(self, ms: int, fn: Any) -> int:
        self.next_id += 1
        self.jobs[self.next_id] = (ms, fn)
        return self.next_id

    def cancel(self, job: int) -> None:
        self.jobs.pop(job, None)
        self.cancelled += 1

    def fire(self) -> None:
        jobs, self.jobs = self.jobs, {}
        for _ms, fn in jobs.values():
            fn()


@pytest.fixture
def setup(tmp_path: Path):  # type: ignore[no-untyped-def]
    store = SQLiteHistoryStore(tmp_path / "h.sqlite3")
    for i in range(60):
        store.add(
            HistoryEntry(
                None, f"2026-12-13T10:{i:02d}:00.000Z", "dictation", f"dictation number {i}"
            )
        )
    store.add(
        HistoryEntry(
            None,
            "2026-12-13T11:30:00.000Z",
            "question",
            "what is a pod",
            answer="Smallest unit in Kubernetes.",
        )
    )
    sched = Scheduler()
    rendered: list[list[HistoryEntry]] = []
    copied: list[str] = []
    status: list[str] = []
    browser = HistoryBrowser(
        store,
        copy=lambda t: copied.append(t) or True,
        render=lambda rows: rendered.append(list(rows)),
        after=sched.after,
        after_cancel=sched.cancel,
        on_status=status.append,
    )
    yield browser, sched, rendered, copied, status, store
    store.close()


def test_lists_50_most_recent(setup) -> None:  # type: ignore[no-untyped-def]
    browser, _s, rendered, *_ = setup
    browser.refresh()
    assert len(rendered[-1]) == LIST_LIMIT == 50
    assert rendered[-1][0].kind == "question"  # mais recente primeiro


def test_incremental_search_is_debounced(setup) -> None:  # type: ignore[no-untyped-def]
    browser, sched, rendered, *_ = setup
    for text in ("p", "po", "pod"):
        browser.on_query_changed(text)
    assert rendered == [] and len(sched.jobs) == 1  # Only the latest keystroke stays scheduled.
    assert sched.cancelled == 2 and next(iter(sched.jobs.values()))[0] == DEBOUNCE_MS == 250
    sched.fire()
    assert [e.text for e in rendered[-1]] == ["what is a pod"]
    browser.on_query_changed("")
    sched.fire()
    assert len(rendered[-1]) == 50  # Empty search returns to the recent list.


def test_copy_text_and_answer(setup) -> None:  # type: ignore[no-untyped-def]
    browser, _s, _r, copied, status, store = setup
    question = store.last()
    assert question is not None
    assert browser.copy(question) and browser.copy(question, answer=True)
    assert copied == ["what is a pod", "Smallest unit in Kubernetes."]
    assert status[-1] == "✓ Copied"
    dictation = store.recent(1, "dictation")[0]
    assert not browser.copy(dictation, answer=True)  # Dictation entries have no answer.


def test_delete_refreshes(setup) -> None:  # type: ignore[no-untyped-def]
    browser, _s, rendered, _c, status, store = setup
    entry = store.last()
    assert entry is not None and browser.delete(entry)
    assert store.get(entry.id or 0) is None
    assert all(e.id != entry.id for e in rendered[-1]) and status[-1] == "Entry deleted"
    assert not browser.delete(entry)  # Already removed.


def test_search_error_shows_status(setup) -> None:  # type: ignore[no-untyped-def]
    browser, _s, rendered, _c, status, store = setup
    store.close()
    browser.refresh()
    assert rendered[-1] == [] and status[-1] == "Error reading history"


def test_close_cancels_pending_search(setup) -> None:  # type: ignore[no-untyped-def]
    browser, sched, *_ = setup
    browser.on_query_changed("x")
    browser.close()
    assert not sched.jobs


def test_preview_and_time_helpers() -> None:
    question = HistoryEntry(1, "2026-12-13T11:30:00.000Z", "question", "a  b", answer="c\nd")
    assert preview(question) == "a b → c d"
    long = HistoryEntry(1, "x", "dictation", "word " * 100)
    assert len(preview(long)) == 160 and preview(long).endswith("…")
    assert local_time("2026-12-13T11:30:00.000Z").count(":") == 1
    assert local_time("junk") == "junk"
