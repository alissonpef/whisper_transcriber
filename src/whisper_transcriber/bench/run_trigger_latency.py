"""Trigger latency (RNF-23, Section 6.2).

1. ``wt trigger ping`` in a new process -> app response (includes Python startup);
2. simulated in-process hotkey: the hotkey backend thread calls ``on_trigger("dictate")``
   -> ``AppController`` (UI scheduler with the same 15 ms interval as Tk) reaches
   ``RECORDING_DICTATE`` with the microphone open.

If the app is running, ``ping`` goes to it (``ping`` does not change state); otherwise the bench
starts its own IPC server just to respond. Targets: p95 <= 300 ms [L]/[M] and <= 400 ms [W]
for trigger; <= 100 ms for in-process hotkey.

Examples::

    uv run poe bench trigger --runs 50
    uv run poe bench trigger --runs 10 --ci     # informational, no target check
"""

from __future__ import annotations

import argparse
import queue
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from tests.fakes import FakeClipboard, FakeSoundDevice, FakeSTT
from whisper_transcriber.app import AppController, AppServices
from whisper_transcriber.audio.capture import SoundDeviceCapture
from whisper_transcriber.bench.metrics import percentile
from whisper_transcriber.bench.results import (
    RESULTS_DIR,
    append_csv,
    os_name,
    run_metadata,
    safe_console,
)
from whisper_transcriber.config import Config
from whisper_transcriber.desktop.injector import Injector
from whisper_transcriber.desktop.notify import LogNotifier
from whisper_transcriber.ipc import AppNotRunning, remove_runtime_files, send_action, start_server
from whisper_transcriber.paths import resolve_paths
from whisper_transcriber.pipelines.dictation import DictationPipeline
from whisper_transcriber.ui.popup_window import POLL_MS

TARGET_TRIGGER_MS = {"linux": 300.0, "macos": 300.0, "windows": 400.0}
TARGET_HOTKEY_MS = 100.0

FIELDS = (
    "git_sha",
    "date",
    "os",
    "os_version",
    "arch",
    "accel",
    "hardware_id",
    "config_hash",
    "kind",
    "runs",
    "p50_ms",
    "p95_ms",
    "max_ms",
    "target_ms",
    "ok",
    "server",
)


def wt_command() -> list[str]:
    scripts = Path(sys.executable).parent
    exe = scripts / ("wt.exe" if sys.platform == "win32" else "wt")
    return [str(exe)] if exe.exists() else [sys.executable, "-m", "whisper_transcriber"]


def measure_trigger(runs: int) -> tuple[list[float], str]:

    paths = resolve_paths().ensure()
    server = None
    try:
        send_action("ping", paths=paths, timeout_s=1.0)
        origin = "app"
    except (AppNotRunning, TimeoutError, OSError, ValueError):
        server = start_server(paths, lambda _m: {"ok": True, "state": "IDLE"})
        origin = "bench"
    cmd = [*wt_command(), "trigger", "ping"]
    samples: list[float] = []
    try:
        for _ in range(runs):
            start = time.perf_counter()
            proc = subprocess.run(  # noqa: S603 (fixed wt trigger command, no shell)
                cmd, capture_output=True, text=True, check=False, timeout=30
            )
            elapsed = (time.perf_counter() - start) * 1000
            if proc.returncode != 0:
                raise SystemExit(f"wt trigger ping failed ({proc.returncode}): {proc.stderr}")
            samples.append(elapsed)
    finally:
        if server is not None:
            server.close()

            remove_runtime_files(paths)
    return samples, origin


class PollingScheduler:
    """Mimics Tk's ``UiScheduler``: queue drained every ``POLL_MS`` on a 'UI' thread."""

    def __init__(self, poll_ms: int) -> None:
        self.poll_s = poll_ms / 1000
        self.tasks: queue.SimpleQueue[Callable[[], None]] = queue.SimpleQueue()
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True, name="fake-ui")
        self.thread.start()

    def __call__(self, task: Callable[[], None]) -> None:
        self.tasks.put(task)

    def _loop(self) -> None:
        while not self._stop.is_set():
            while True:
                try:
                    self.tasks.get_nowait()()
                except queue.Empty:
                    break
            time.sleep(self.poll_s)

    def close(self) -> None:
        self._stop.set()


class EventView:
    """Minimal view: signals when the controller enters a state."""

    def __init__(self) -> None:
        self.events: dict[str, threading.Event] = {}
        self.times: dict[str, float] = {}

    def wait_for(self, state: str) -> threading.Event:
        event = threading.Event()
        self.events[state] = event
        return event

    def set_state(self, state: Any, detail: str = "") -> None:
        _ = detail
        self.times[state.value] = time.perf_counter()
        event = self.events.pop(state.value, None)
        if event is not None:
            event.set()

    def show_partial(self, text: str) -> None: ...
    def append_final(self, text: str) -> None: ...
    def set_text(self, text: str) -> None: ...
    def get_text(self) -> str:
        return ""

    def set_rewrite_available(self, can_undo: bool) -> None: ...
    def show_window(self, focus: bool = False) -> None: ...
    def notify_status(self, text: str, kind: str = "info") -> None: ...


def measure_hotkey(runs: int) -> list[float]:

    silence = np.zeros(16_000 * 600, np.float32)  # Open microphone without speech.
    sd = FakeSoundDevice(silence, autoplay=True, realtime=True)
    pipeline = DictationPipeline(
        Config(), stt=FakeSTT([""]), capture=SoundDeviceCapture(sd_module=sd)
    )
    view = EventView()
    ui = PollingScheduler(POLL_MS)
    ticks = iter(range(10**9))
    controller = AppController(
        pipeline=pipeline,
        injector=Injector(FakeClipboard(), None, LogNotifier()),
        view=view,
        schedule=ui,
        services=AppServices(clock=lambda: float(next(ticks))),
    )
    idle = view.wait_for("IDLE")
    controller.load()
    if not idle.wait(30):
        raise SystemExit("controller did not load")

    samples: list[float] = []
    try:
        for _ in range(runs):
            recording = view.wait_for("RECORDING_DICTATE")
            start = time.perf_counter()
            # a thread do backend de atalhos chama on_trigger (como RegisterHotKey/pynput)
            threading.Thread(target=controller.trigger, args=("dictate",), daemon=True).start()
            if not recording.wait(5):
                raise SystemExit("hotkey did not start recording")
            samples.append((view.times["RECORDING_DICTATE"] - start) * 1000)
            idle = view.wait_for("IDLE")
            controller.trigger("cancel")
            if not idle.wait(10):
                raise SystemExit("cancel did not return to IDLE")
            time.sleep(0.05)
    finally:
        ui.close()
    return samples


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--ci", action="store_true", help="informational: do not evaluate targets")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    safe_console()

    system = os_name()
    out = args.out or RESULTS_DIR / f"trigger_{system}.csv"
    meta = run_metadata("n/a", {"runs": args.runs})

    trigger, origin = measure_trigger(args.runs)
    hotkey = measure_hotkey(args.runs)

    rows = []
    for kind, samples, target in (
        ("wt_trigger_ping", trigger, TARGET_TRIGGER_MS.get(system, 300.0)),
        ("hotkey_in_process", hotkey, TARGET_HOTKEY_MS),
    ):
        p95 = percentile(samples, 95)
        rows.append(
            {
                **meta,
                "kind": kind,
                "runs": len(samples),
                "p50_ms": round(percentile(samples, 50), 1),
                "p95_ms": round(p95, 1),
                "max_ms": round(max(samples), 1),
                "target_ms": "" if args.ci else target,
                "ok": "" if args.ci else int(p95 <= target),
                "server": origin if kind == "wt_trigger_ping" else "in-process",
            }
        )
        verdict = "" if args.ci else ("OK" if p95 <= target else "ABOVE TARGET")
        sys.stdout.write(
            str(
                f"{kind}: p50={rows[-1]['p50_ms']} ms"
                f" p95={rows[-1]['p95_ms']} ms max={rows[-1]['max_ms']} ms"
                f" (target {target:.0f} ms) {verdict}"
            )
            + "\n"
        )
    append_csv(out, rows, FIELDS)
    sys.stdout.write(str(f"CSV: {out}") + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
