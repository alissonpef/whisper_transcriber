"""[M] Unix socket IPC on macOS (short path, no ``/proc``)."""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any

import pytest

from whisper_transcriber.ipc import MAX_UNIX_PATH, ipc_address, send_action, start_server
from whisper_transcriber.paths import AppPaths, resolve_paths

pytestmark = pytest.mark.macos


class Recorder:
    def __init__(self) -> None:
        self.actions: list[str] = []
        self.seen = threading.Event()

    def __call__(self, message: dict[str, Any]) -> dict[str, Any]:
        if message["action"] != "ping":
            self.actions.append(message["action"])
            self.seen.set()
        return {"ok": True, "state": "IDLE"}


def test_long_runtime_path_falls_back_to_tmp() -> None:
    # macOS TMPDIR can exceed the Unix socket path limit.
    paths = resolve_paths()
    long_paths = AppPaths(
        paths.config_dir, paths.data_dir, paths.log_dir, paths.runtime_dir / ("x" * 120)
    )
    address = ipc_address(long_paths).address
    assert Path(address).parent.name == f"wt-{os.getuid()}"
    assert Path(address).name == "ipc.sock"
    assert len(address.encode()) <= MAX_UNIX_PATH


def test_unix_socket_roundtrip() -> None:
    paths = resolve_paths().ensure()
    handler = Recorder()
    server = start_server(paths, handler)
    try:
        assert send_action("ask", paths=paths)["ok"] is True
        assert handler.seen.wait(2.0) and handler.actions == ["ask"]
        assert Path(ipc_address(paths).address).exists()
    finally:
        server.close()
    assert not Path(ipc_address(paths).address).exists()
