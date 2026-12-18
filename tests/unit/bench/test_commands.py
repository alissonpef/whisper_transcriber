"""Exercise the benchmark entry point and the local SQLite benchmark."""

import csv
import sys
from pathlib import Path

import pytest

from whisper_transcriber.bench.__main__ import main


def test_history_benchmark_runs_from_entry_point(tmp_path: Path) -> None:
    """Write benchmark output for real local SQLite without downloading models."""
    output = tmp_path / "search.csv"
    original_args = sys.argv
    with pytest.raises(SystemExit) as result:
        main(
            [
                "history",
                "--rows",
                "20",
                "--repeats",
                "1",
                "--seed",
                "1234",
                "--no-fts",
                "--out",
                str(output),
            ]
        )
    assert result.value.code == 0
    assert sys.argv is original_args
    with output.open(encoding="utf-8", newline="") as stream:
        row = next(csv.DictReader(stream))
    assert row["mode"] == "like"
    assert row["rows"] == "20"
    assert int(row["queries"]) > 0
    assert float(row["p95_ms"]) >= 0


def test_history_benchmark_rejects_zero_repeats(tmp_path: Path) -> None:
    output = tmp_path / "search.csv"
    with pytest.raises(SystemExit) as result:
        main(["history", "--repeats", "0", "--out", str(output)])
    assert result.value.code == 2
    assert not output.exists()
