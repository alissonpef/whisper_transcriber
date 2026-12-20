"""Portabilidade (R31, regra 5.6-10): nada de APIs POSIX soltas; CLI sem extras."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src" / "whisper_transcriber"

# só existem em POSIX; no Windows os.kill(pid, 0) chega a encerrar o processo (G17)
POSIX_ONLY = {("os", "kill"), ("signal", "pause"), ("os", "getuid"), ("os", "killpg")}


def _is_posix_guard(test: ast.expr) -> bool:
    """``sys.platform != "win32"``, ``os.name == "posix"``, ``hasattr(os, "...")`` e afins."""
    source = ast.unparse(test)
    return any(
        marker in source
        for marker in (
            "sys.platform != 'win32'",
            'sys.platform != "win32"',
            "os.name == 'posix'",
            'os.name == "posix"',
            "hasattr(os, ",
        )
    )


def _unguarded_calls(tree: ast.AST) -> list[tuple[int, str]]:
    found: list[tuple[int, str]] = []

    def visit(node: ast.AST, guarded: bool) -> None:
        if isinstance(node, ast.If | ast.IfExp):
            visit(node.test, guarded)
            body = node.body if isinstance(node.body, list) else [node.body]
            for child in body:
                visit(child, guarded or _is_posix_guard(node.test))
            orelse = node.orelse if isinstance(node.orelse, list) else [node.orelse]
            for child in orelse:
                visit(child, guarded)
            return
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and (node.func.value.id, node.func.attr) in POSIX_ONLY
            and not guarded
        ):
            found.append((node.lineno, f"{node.func.value.id}.{node.func.attr}"))
        for child in ast.iter_child_nodes(node):
            visit(child, guarded)

    visit(tree, False)
    return found


def test_no_os_kill_outside_posix_guard() -> None:
    offenders = []
    for path in sorted(SRC.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for line, call in _unguarded_calls(tree):
            offenders.append(f"{path.relative_to(SRC)}:{line}: {call}")
    assert offenders == []


def test_guard_detector_flags_unguarded_kill() -> None:
    bad = ast.parse("import os\nos.kill(1, 0)\n")
    good = ast.parse('import os, sys\nif sys.platform != "win32":\n    os.kill(1, 0)\n')
    ternary = ast.parse('import os\nuid = os.getuid() if hasattr(os, "getuid") else 0\n')
    assert _unguarded_calls(bad) == [(2, "os.kill")]
    assert _unguarded_calls(good) == []
    assert _unguarded_calls(ternary) == []


_BLOCK_EXTRAS = r"""
import importlib.abc, json, sys

BLOCKED = ("llama_cpp", "piper", "piper_tts", "google.genai", "jiwer", "datasets")

class Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name in BLOCKED or name.startswith(tuple(b + "." for b in BLOCKED)):
            raise ImportError(f"extra bloqueado no teste: {name}")
        return None

sys.meta_path.insert(0, Blocker())

from whisper_transcriber import cli

parser = cli.build_parser()
light = not any(m in sys.modules for m in ("numpy", "ctranslate2", "faster_whisper", "tkinter"))

from whisper_transcriber import runtime  # Heavy imports occur inside _run.
from whisper_transcriber.config import load_config
from whisper_transcriber.desktop.doctor import DoctorOptions, collect

report = collect(load_config(), DoctorOptions(cuda_devices=lambda: 0, check_models=False,
                                               probe_hotkey=False))
print(json.dumps({"light": light, "llm_installed": report["llm"]["installed"],
                  "device": report["stt"]["device"]}))
"""


def test_cli_imports_without_extras() -> None:
    proc = subprocess.run(  # noqa: S603 (fixed sys.executable probe, no shell)
        [sys.executable, "-c", _BLOCK_EXTRAS],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    result = json.loads(proc.stdout.strip().splitlines()[-1])
    assert result == {"light": True, "llm_installed": False, "device": "cpu"}
