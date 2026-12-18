"""[W] Named pipe IPC: single instance via FILE_FLAG_FIRST_PIPE_INSTANCE (RF-32)."""

from __future__ import annotations

import secrets
from typing import Any

import pytest

from whisper_transcriber.ipc import (
    AlreadyRunning,
    IpcServer,
    ipc_address,
    send_action,
    start_server,
)
from whisper_transcriber.paths import resolve_paths

pytestmark = pytest.mark.windows


def _handler(message: dict[str, Any]) -> dict[str, Any]:
    return {"ok": True, "state": "IDLE"}


def test_named_pipe_single_instance() -> None:
    paths = resolve_paths().ensure()
    addr = ipc_address(paths)
    assert addr.family == "AF_PIPE"
    first = IpcServer(addr, secrets.token_bytes(32), _handler)
    first.start()
    try:
        # o 2º Listener no mesmo nome falha: o CPython cria o pipe com
        # FILE_FLAG_FIRST_PIPE_INSTANCE enquanto o 1º existir
        second = IpcServer(addr, secrets.token_bytes(32), _handler)
        with pytest.raises(AlreadyRunning):
            second.start()
    finally:
        first.close()

    # depois que o dono fecha, o nome fica livre de novo
    third = IpcServer(addr, secrets.token_bytes(32), _handler)
    third.start()
    third.close()


def test_start_server_keeps_owner_key_when_losing() -> None:
    paths = resolve_paths().ensure()
    owner = start_server(paths, _handler)
    try:
        key = paths.ipc_key_file.read_bytes()
        with pytest.raises(AlreadyRunning):
            start_server(paths, _handler)
        assert paths.ipc_key_file.read_bytes() == key
        assert send_action("ping", paths=paths)["ok"] is True
    finally:
        owner.close()
