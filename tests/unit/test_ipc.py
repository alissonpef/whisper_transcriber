"""Local IPC (RF-31/32, RNF-26): real address of the current OS (AF_UNIX or AF_PIPE)."""

from __future__ import annotations

import ast
import inspect
import json
import logging
import os
import pickle
import threading
from collections.abc import Iterator
from multiprocessing.connection import Client
from pathlib import Path
from typing import Any

import pytest

from whisper_transcriber import cli, ipc, runtime
from whisper_transcriber.config import load_config
from whisper_transcriber.ipc import (
    AlreadyRunning,
    AppNotRunning,
    IpcServer,
    ipc_address,
    send_action,
    start_server,
)
from whisper_transcriber.paths import AppPaths, resolve_paths

UNPICKLED: list[str] = []


def test_decode_rejects_non_object_json() -> None:
    with pytest.raises(TypeError, match="not a JSON object"):
        ipc.decode(b"[]")


@pytest.mark.skipif(os.name != "posix", reason="POSIX directory permissions")
def test_fallback_socket_directory_must_be_private(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ipc.tempfile, "gettempdir", lambda: str(tmp_path))
    socket_path = ipc._fallback_socket()
    ipc._ensure_private_fallback(socket_path)
    assert socket_path.parent.stat().st_mode & 0o777 == 0o700
    socket_path.parent.chmod(0o755)
    with pytest.raises(PermissionError, match="not private"):
        ipc._ensure_private_fallback(socket_path)


def _mark_unpickled() -> str:
    UNPICKLED.append("executed")
    return "pwned"


class _Exploit:
    def __reduce__(self) -> tuple[Any, tuple[()]]:
        return (_mark_unpickled, ())


class Recorder:
    def __init__(self, state: str = "RECORDING") -> None:
        self.actions: list[str] = []
        self.state = state
        self.event = threading.Event()

    def __call__(self, message: dict[str, Any]) -> dict[str, Any]:
        # ping is the single-instance/liveness probe; like _IpcRouter, it is not queued.
        if message["action"] != "ping":
            self.actions.append(message["action"])
        self.event.set()
        return {"ok": True, "state": self.state}


@pytest.fixture
def paths() -> AppPaths:
    return resolve_paths().ensure()


@pytest.fixture
def server(paths: AppPaths) -> Iterator[tuple[IpcServer, Recorder]]:
    handler = Recorder()
    srv = start_server(paths, handler)
    try:
        yield srv, handler
    finally:
        srv.close()


@pytest.fixture
def restore_logging() -> Iterator[None]:
    yield
    root = logging.getLogger("whisper_transcriber")
    for handler in list(root.handlers):
        root.removeHandler(handler)
        handler.close()


def test_roundtrip_dictate_action(server: tuple[IpcServer, Recorder], paths: AppPaths) -> None:
    srv, handler = server
    assert srv.addr.family == ("AF_PIPE" if ipc.current_os() == "windows" else "AF_UNIX")
    reply = send_action("dictate", paths=paths)
    assert reply == {"ok": True, "state": "RECORDING"}
    assert handler.actions == ["dictate"]
    # ping responds without forwarding through the controller as a user action.
    assert send_action("ping", paths=paths)["ok"] is True


def test_rejects_wrong_authkey(server: tuple[IpcServer, Recorder], paths: AppPaths) -> None:
    _srv, handler = server
    with pytest.raises(AppNotRunning):
        send_action("dictate", paths=paths, authkey=b"\x00" * ipc.KEY_BYTES)
    assert handler.actions == []
    # Server stays up for callers holding the valid key.
    assert send_action("show", paths=paths)["ok"] is True
    assert handler.actions == ["show"]


def test_never_unpickles(server: tuple[IpcServer, Recorder], paths: AppPaths) -> None:
    srv, handler = server
    # 1) Inspection: send_bytes/recv_bytes only; no send()/recv() (which use pickle).
    tree = ast.parse(inspect.getsource(ipc))
    calls = {
        node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    assert {"send", "recv"}.isdisjoint(calls)
    assert {"send_bytes", "recv_bytes"} <= calls
    assert "pickle" not in {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }

    # 2) Real pickle payloads are rejected without being deserialized.
    UNPICKLED.clear()
    key = paths.ipc_key_file.read_bytes()
    with Client(srv.addr.address, family=srv.addr.family, authkey=key) as conn:
        conn.send_bytes(pickle.dumps(_Exploit()))
        assert conn.poll(2.0)
        reply = json.loads(conn.recv_bytes().decode("utf-8"))
    assert reply == {"ok": False, "error": "message is not JSON"}
    assert UNPICKLED == []
    assert handler.actions == []


def test_invalid_messages_are_rejected(server: tuple[IpcServer, Recorder], paths: AppPaths) -> None:
    srv, handler = server
    key = paths.ipc_key_file.read_bytes()
    for payload in (b"[1, 2]", json.dumps({"v": 99, "action": "dictate"}).encode()):
        with Client(srv.addr.address, family=srv.addr.family, authkey=key) as conn:
            conn.send_bytes(payload)
            assert conn.poll(2.0)
            reply = json.loads(conn.recv_bytes().decode("utf-8"))
        assert reply["ok"] is False
    assert handler.actions == []


def test_authkey_is_32_random_bytes(server: tuple[IpcServer, Recorder], paths: AppPaths) -> None:
    key = paths.ipc_key_file.read_bytes()
    assert len(key) == 32
    assert key != ipc.create_authkey(resolve_paths())  # Fresh key on every `wt run`.


def test_second_instance_forwards_and_exits(
    server: tuple[IpcServer, Recorder], paths: AppPaths, restore_logging: None
) -> None:
    _srv, handler = server
    key_before = paths.ipc_key_file.read_bytes()

    assert runtime.run_app(cfg=load_config()) == 0
    assert runtime.run_app(record=True, cfg=load_config()) == 0

    assert handler.actions == ["show", "dictate"]
    # The 2nd instance neither overwrites the key nor deletes files of the 1st.
    assert paths.ipc_key_file.read_bytes() == key_before
    assert send_action("ping", paths=paths)["ok"] is True


def test_second_server_raises_already_running(
    server: tuple[IpcServer, Recorder], paths: AppPaths
) -> None:
    with pytest.raises(AlreadyRunning):
        start_server(paths, Recorder())
    assert send_action("ping", paths=paths)["ok"] is True


def test_server_restarts_after_close(paths: AppPaths) -> None:
    first = start_server(paths, Recorder())
    first.close()
    handler = Recorder()
    second = start_server(paths, handler)
    try:
        assert send_action("dictate", paths=paths)["ok"] is True
        assert handler.actions == ["dictate"]
    finally:
        second.close()


def test_trigger_exit_code_2_when_not_running(
    paths: AppPaths, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawned: list[list[str]] = []
    monkeypatch.setattr(cli, "spawn_detached", lambda argv, **_kw: spawned.append(list(argv)))

    assert cli.main(["trigger", "show"]) == cli.EXIT_NOT_RUNNING
    assert "not running" in capsys.readouterr().err

    assert cli.main(["trigger", "ping", "--json"]) == cli.EXIT_NOT_RUNNING
    assert json.loads(capsys.readouterr().out)["error"] == "not_running"

    # Orphan key from a dead process: same result (no PID, no os.kill).
    ipc.create_authkey(paths)
    assert cli.main(["trigger", "cancel"]) == cli.EXIT_NOT_RUNNING
    assert spawned == []


def test_trigger_dictate_starts_app_when_not_running(
    paths: AppPaths, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawned: list[list[str]] = []
    monkeypatch.setattr(cli, "spawn_detached", lambda argv, **_kw: spawned.append(list(argv)))
    assert cli.main(["trigger", "dictate", "--json"]) == cli.EXIT_OK
    assert json.loads(capsys.readouterr().out)["started"] is True
    assert len(spawned) == 1
    assert spawned[0][-4:] == ["-m", "whisper_transcriber", "run", "--record"]


def test_trigger_forwards_to_running_app(
    server: tuple[IpcServer, Recorder], capsys: pytest.CaptureFixture[str]
) -> None:
    _srv, handler = server
    assert cli.main(["trigger", "dictate"]) == cli.EXIT_OK
    assert capsys.readouterr().out.strip() == "RECORDING"
    assert handler.actions == ["dictate"]


def test_spawn_detached_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []

    def popen(argv: list[str], **kwargs: Any) -> None:
        calls.append({"argv": argv, **kwargs})

    for platform in ("win32", "linux", "darwin"):
        monkeypatch.setattr(cli.sys, "platform", platform)
        cli.spawn_detached(["wt", "run"], popen=popen)
    win, linux, mac = calls
    assert win["creationflags"] == cli.DETACHED_PROCESS | cli.CREATE_NEW_PROCESS_GROUP
    assert "start_new_session" not in win
    assert linux["start_new_session"] is True and mac["start_new_session"] is True
    assert all(c["stdin"] is not None and c["close_fds"] for c in calls)


def test_ipc_address_per_os(paths: AppPaths, monkeypatch: pytest.MonkeyPatch) -> None:
    win = ipc_address(paths, "windows")
    assert win.family == "AF_PIPE"
    assert win.address.startswith("\\\\.\\pipe\\whisper-transcriber-")
    if hasattr(ipc.os, "getuid"):
        unix = ipc_address(paths, "linux")
        assert unix.family == "AF_UNIX"
        assert unix.address == str(paths.ipc_socket)
        long_paths = AppPaths(
            paths.config_dir, paths.data_dir, paths.log_dir, paths.runtime_dir / ("x" * 120)
        )
        address = Path(ipc_address(long_paths, "macos").address)
        assert address.name == "ipc.sock"
        assert address.parent.name == f"wt-{os.getuid()}"
        assert len(str(address).encode()) <= ipc.MAX_UNIX_PATH


def test_router_queues_until_controller_attached() -> None:
    router = runtime._IpcRouter()
    assert router({"action": "dictate"}) == {"ok": True, "state": "LOADING"}
    assert router({"action": "ping"}) == {"ok": True, "state": "LOADING"}
    seen: list[str] = []

    def trigger(action: str) -> str:
        seen.append(action)
        return "RECORDING"

    router.attach(trigger)
    assert seen == ["dictate"]  # ping is not queued.
    assert router({"action": "cancel"}) == {"ok": True, "state": "RECORDING"}
    assert seen == ["dictate", "cancel"]


def test_ipc_helpers_pid_files_and_handle_errors(paths: AppPaths) -> None:

    pid_path = ipc.write_pid_file(paths)
    assert pid_path.is_file() and pid_path.read_text(encoding="ascii").isdigit()
    assert ipc.file_mode(pid_path) >= 0

    ipc.create_authkey(paths)
    ipc.remove_runtime_files(paths)
    assert not pid_path.exists() and not paths.ipc_key_file.exists()

    # _handle: malformed JSON, invalid version, handler exception, and closed connection.
    srv = IpcServer(
        ipc.ipc_address(paths), b"k" * 32, lambda _m: (_ for _ in ()).throw(RuntimeError("boom"))
    )
    sent: list[bytes] = []

    class FakeConn:
        def __init__(self, payload: bytes) -> None:
            self.payload = payload

        def poll(self, _t: float) -> bool:
            return True

        def recv_bytes(self, _n: int) -> bytes:
            return self.payload

        def send_bytes(self, data: bytes) -> None:
            sent.append(data)

    srv._handle(FakeConn(b"not-json"))
    assert ipc.decode(sent[-1]) == {"ok": False, "error": "message is not JSON"}

    srv._handle(FakeConn(ipc.encode({"v": 999, "action": "ping"})))
    assert ipc.decode(sent[-1]) == {"ok": False, "error": "invalid message"}

    srv._handle(FakeConn(ipc.encode({"v": ipc.PROTOCOL_VERSION, "action": "dictate"})))
    assert ipc.decode(sent[-1]) == {"ok": False, "error": "RuntimeError"}
