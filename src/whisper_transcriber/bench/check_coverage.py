"""Minimum coverage per package (RNF-20, T3.2), from ``coverage.xml``.

Floor per area (percentage of covered lines, sum of lines across all files in the area):

- ``stt/``, ``audio/``, ``history/``, ``llm/router.py``, ``desktop/injector.py``, ``ipc.py``: 70%
- ``desktop/<os>/`` for the OS the script is running on: 60% (``linux`` on Linux only,
  ``windows`` on Windows only, ``macos`` on macOS only; other folders do not count on this runner)

Usage (in CI, after pytest with ``--cov-report=xml``)::

    uv run python -m whisper_transcriber.bench.check_coverage coverage.xml

Exits with 0 if all floors are met, 1 if any fails, 2 if the XML does not exist or any area
has no measured files (a floor that measures nothing cannot pass).
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from defusedxml import ElementTree as ET

PACKAGE = "whisper_transcriber"
FLOOR_CORE = 70.0
FLOOR_PLATFORM = 60.0
CORE_AREAS = (
    "stt/",
    "audio/",
    "history/",
    "llm/router.py",
    "desktop/injector.py",
    "ipc.py",
)
PLATFORM_DIR = {"linux": "linux", "win32": "windows", "darwin": "macos"}


@dataclass(frozen=True, slots=True)
class AreaResult:
    area: str
    floor: float
    covered: int
    total: int

    @property
    def percent(self) -> float:
        return 100.0 * self.covered / self.total if self.total else 0.0

    @property
    def measured(self) -> bool:
        return self.total > 0

    @property
    def passed(self) -> bool:
        return self.measured and self.percent >= self.floor


def file_lines(xml_path: Path) -> dict[str, tuple[int, int]]:
    """``path relative to whisper_transcriber/`` -> (covered lines, measured lines)."""
    result: dict[str, tuple[int, int]] = {}
    root = ET.parse(xml_path).getroot()
    if root is None:
        raise ValueError("Coverage report has no root element")
    for cls in root.iter("class"):
        filename = (cls.get("filename") or "").replace("\\", "/")
        marker = f"{PACKAGE}/"
        if marker not in filename:
            continue
        relative = filename.split(marker, 1)[1]
        lines = [line for line in cls.iter("line")]
        covered = sum(1 for line in lines if int(line.get("hits", "0")) > 0)
        old = result.get(relative, (0, 0))
        result[relative] = (old[0] + covered, old[1] + len(lines))
    return result


def evaluate(files: Mapping[str, tuple[int, int]], platform: str) -> list[AreaResult]:
    areas: list[tuple[str, float]] = [(a, FLOOR_CORE) for a in CORE_AREAS]
    folder = PLATFORM_DIR.get(platform)
    if folder:
        areas.append((f"desktop/{folder}/", FLOOR_PLATFORM))
    results = []
    for area, floor in areas:
        picked = [
            v for k, v in files.items() if k == area or (area.endswith("/") and k.startswith(area))
        ]
        results.append(
            AreaResult(area, floor, sum(c for c, _ in picked), sum(t for _, t in picked))
        )
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("xml", nargs="?", type=Path, default=Path("coverage.xml"))
    parser.add_argument("--platform", default=sys.platform, help="default: sys.platform")
    args = parser.parse_args(argv)
    if not args.xml.is_file():
        sys.stderr.write(
            str(f"error: {args.xml} does not exist (run pytest with --cov-report=xml)") + "\n"
        )
        return 2

    results = evaluate(file_lines(args.xml), args.platform)
    sys.stdout.write(str(f"{'area':<24} {'coverage':>10} {'floor':>6}  result") + "\n")
    for r in results:
        status = "OK" if r.passed else ("FAILED" if r.measured else "NO DATA")
        sys.stdout.write(str(f"{r.area:<24} {r.percent:>9.1f}% {r.floor:>5.0f}%  {status}") + "\n")
    if any(not r.measured for r in results):
        return 2
    return 0 if all(r.passed for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
