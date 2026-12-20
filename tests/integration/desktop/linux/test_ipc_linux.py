"""[L] Unix socket IPC: stale socket recovered, SIGUSR1 -> dictate, 0600 permissions."""

from __future__ import annotations

import os
import signal
import socket
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from whisper_transcriber.ipc import (
    file_mode,
    install_signal_handlers,
    ipc_address,
    send_action,
    start_server,
    write_pid_file,
)
from whisper_transcriber.paths import AppPaths, resolve_paths

pytestmark = pytest.mark.linux


class Recorder:
    def __init__(self) -> None:
        self.actions: list[str] = []

    def __call__(self, message: dict[str, Any]) -> dict[str, Any]:
        if message["action"] != "ping":
            self.actions.append(message["action"])
        return {"ok": True, "state": "IDLE"}


@pytest.fixture
def paths() -> AppPaths:
    return resolve_paths().ensure()


@pytest.fixture
def restore_signals() -> Iterator[None]:
    saved = {s: signal.getsignal(s) for s in (signal.SIGUSR1, signal.SIGUSR2)}
    yield
    for signum, handler in saved.items():
        signal.signal(signum, handler)


def test_stale_socket_recovered(paths: AppPaths) -> None:
    addr = ipc_address(paths)
    # Orphan socket: the file exists, but nothing is listening (app exited without cleanup).
    orphan = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    orphan.bind(addr.address)
    orphan.close()
    assert Path(addr.address).exists()

    handler = Recorder()
    server = start_server(paths, handler)
    try:
        assert send_action("dictate", paths=paths)["ok"] is True
        assert handler.actions == ["dictate"]
    finally:
        server.close()
    assert not Path(addr.address).exists()


def test_sigusr1_maps_to_dictate(restore_signals: None) -> None:
    received: list[str] = []
    done = threading.Event()

    def trigger(action: str) -> None:  # Real handler only enqueues on the controller.
        received.append(action)
        done.set()

    assert install_signal_handlers(trigger) == ["SIGUSR1", "SIGUSR2"]
    os.kill(os.getpid(), signal.SIGUSR1)
    assert done.wait(2.0)
    done.clear()
    os.kill(os.getpid(), signal.SIGUSR2)
    assert done.wait(2.0)
    assert received == ["dictate", "ask"]


def test_socket_permissions_0600(paths: AppPaths) -> None:
    server = start_server(paths, Recorder())
    try:
        assert file_mode(paths.ipc_key_file) == 0o600
        assert file_mode(Path(ipc_address(paths).address)) == 0o600
        assert file_mode(paths.runtime_dir) == 0o700
    finally:
        server.close()


def test_pid_file_written_in_runtime_dir(paths: AppPaths) -> None:
    pid_file = write_pid_file(paths)
    assert pid_file.parent == paths.runtime_dir
    assert pid_file.read_text(encoding="ascii") == str(os.getpid())
