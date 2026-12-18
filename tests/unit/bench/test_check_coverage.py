"""``bench/check_coverage.py``: per-area and per-OS floors, and failure when nothing is measured."""

from __future__ import annotations

from pathlib import Path

import pytest
from defusedxml.common import EntitiesForbidden

from whisper_transcriber.bench import check_coverage as cc


def _xml(tmp_path: Path, files: dict[str, tuple[int, int]]) -> Path:
    classes = []
    for name, (covered, total) in files.items():
        lines = "".join(
            f'<line number="{i}" hits="{1 if i < covered else 0}"/>' for i in range(total)
        )
        classes.append(
            f'<class filename="src/whisper_transcriber/{name}"><lines>{lines}</lines></class>'
        )
    path = tmp_path / "coverage.xml"
    path.write_text(
        f"<coverage><packages><package><classes>{''.join(classes)}</classes></package>"
        "</packages></coverage>",
        encoding="utf-8",
    )
    return path


FULL = {
    "stt/a.py": (80, 100),
    "audio/a.py": (90, 100),
    "history/a.py": (75, 100),
    "llm/router.py": (70, 100),
    "desktop/injector.py": (71, 100),
    "ipc.py": (100, 100),
    "desktop/windows/paste.py": (60, 100),
    "desktop/linux/clipboard.py": (0, 100),  # Ignored on Windows.
}


def test_passes_at_exact_floors_and_ignores_other_os(tmp_path: Path) -> None:
    files = cc.file_lines(_xml(tmp_path, FULL))
    results = cc.evaluate(files, "win32")
    assert all(r.passed for r in results)
    assert [r.area for r in results][-1] == "desktop/windows/"


def test_fails_below_floor(tmp_path: Path) -> None:
    low = {**FULL, "stt/a.py": (69, 100)}
    results = cc.evaluate(cc.file_lines(_xml(tmp_path, low)), "win32")
    assert [r.area for r in results if not r.passed] == ["stt/"]


def test_platform_floor_applies_to_runner_os_only(tmp_path: Path) -> None:
    files = cc.file_lines(_xml(tmp_path, FULL))
    linux = {r.area: r for r in cc.evaluate(files, "linux")}
    assert not linux["desktop/linux/"].passed  # The Linux floor is not met.
    assert "desktop/windows/" not in linux


def test_main_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    good = _xml(tmp_path, FULL)
    assert cc.main([str(good), "--platform", "win32"]) == 0
    assert cc.main([str(good), "--platform", "linux"]) == 1
    assert cc.main([str(tmp_path / "nope.xml")]) == 2
    empty = _xml(tmp_path, {"stt/a.py": (10, 10)})
    assert cc.main([str(empty), "--platform", "win32"]) == 2  # Areas have no data.
    assert "NO DATA" in capsys.readouterr().out


def test_rejects_xml_entities(tmp_path: Path) -> None:
    report = tmp_path / "coverage.xml"
    report.write_text(
        '<!DOCTYPE coverage [<!ENTITY secret SYSTEM "file:///sensitive">]>'
        '<coverage><class filename="&secret;"/></coverage>',
        encoding="utf-8",
    )
    with pytest.raises(EntitiesForbidden):
        cc.file_lines(report)
