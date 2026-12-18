"""Write a hardware summary under the local benchmark output directory.

uv run python -m whisper_transcriber.bench.hardware
"""

from __future__ import annotations

import importlib
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from whisper_transcriber.bench.results import (
    RESULTS_DIR,
    os_name,
    os_version,
)


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(  # noqa: S603 (fixed benchmark probes, no shell)
            cmd, capture_output=True, text=True, timeout=10, check=False
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def cpu_name() -> str:
    if sys.platform == "win32":
        out = _run(
            ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"]
        )
        return out or platform.processor()
    if sys.platform == "darwin":
        return _run(["sysctl", "-n", "machdep.cpu.brand_string"]) or platform.processor()
    for line in Path("/proc/cpuinfo").read_text(errors="ignore").splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.processor()


def ram_gb() -> str:
    try:
        psutil = importlib.import_module("psutil")

        return f"{psutil.virtual_memory().total / 2**30:.1f} GB"
    except ImportError:
        return "n/a"


def gpu_lines() -> list[str]:
    if not shutil.which("nvidia-smi"):
        return ["- NVIDIA GPU: not found (nvidia-smi missing)"]
    out = _run(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]
    )
    cuda = ""
    for line in _run(["nvidia-smi"]).splitlines():
        # "CUDA Version: 12.4" (drivers antigos) ou "CUDA UMD Version: 13.5" (recentes)
        for label in ("CUDA Version:", "CUDA UMD Version:"):
            if label in line:
                cuda = line.split(label)[1].strip(" |")
    lines = [f"- GPU: {row}" for row in out.splitlines()]
    return [*lines, f"- CUDA (driver): {cuda or 'n/a'}"]


def linux_session() -> list[str]:
    if sys.platform != "linux":
        return []
    distro = ""
    os_release = Path("/etc/os-release")
    if os_release.exists():
        for line in os_release.read_text().splitlines():
            if line.startswith("PRETTY_NAME="):
                distro = line.split("=", 1)[1].strip('"')
    return [
        f"- Distro: {distro or 'n/a'}",
        f"- Session: {os.environ.get('XDG_SESSION_TYPE', 'n/a')} / "
        f"{os.environ.get('XDG_CURRENT_DESKTOP', 'n/a')}",
    ]


def main() -> int:
    host = platform.node()
    path = RESULTS_DIR / f"HARDWARE_{host}_{os_name()}.md"
    lines = [
        f"# Hardware — {host} ({os_name()})",
        "",
        f"- OS: {platform.system()} {platform.release()} ({os_version()})",
        f"- Architecture: {platform.machine()}",
        f"- CPU: {cpu_name()} ({os.cpu_count()} logical threads)",
        f"- RAM: {ram_gb()}",
        *gpu_lines(),
        *linux_session(),
        f"- Python: {platform.python_version()} ({platform.python_implementation()})",
    ]
    try:
        importlib.import_module("ctranslate2")
        ctranslate2 = sys.modules["ctranslate2"]

        lines.append(
            f"- CTranslate2: {ctranslate2.__version__}; "
            f"get_cuda_device_count()={ctranslate2.get_cuda_device_count()}"
        )
    except ImportError:
        pass
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    sys.stdout.write(str(path) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
