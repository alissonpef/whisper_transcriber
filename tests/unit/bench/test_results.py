"""Behavioral checks for benchmark scoring and result files."""

import csv
import math
from pathlib import Path

from whisper_transcriber.bench import normalize, results


def test_term_scoring_respects_accents_and_word_boundaries() -> None:
    assert normalize.term_hit("café", "CAFÉ cache")
    assert not normalize.term_hit("pod", "podcast")
    assert normalize.term_accuracy([(("café", "pod"), "Cafe and pod")]) == 1.0
    assert math.isnan(normalize.term_accuracy([]))
    assert normalize.tail_hit("pull request", "open the pull request now")
    assert not normalize.tail_hit("pull request", "pull request has several later words", window=2)


def test_results_append_header_once_and_hash_configuration(tmp_path: Path) -> None:
    destination = tmp_path / "nested" / "results.csv"
    results.append_csv(destination, [{"name": "first", "ignored": 1}], ["name"])
    results.append_csv(destination, [{"name": "second"}], ["name"])
    with destination.open(encoding="utf-8", newline="") as stream:
        assert list(csv.DictReader(stream)) == [{"name": "first"}, {"name": "second"}]
    assert results.config_hash({"a": 1, "b": 2}) == results.config_hash({"b": 2, "a": 1})
    assert results.config_hash({"a": 1}) != results.config_hash({"a": 2})
