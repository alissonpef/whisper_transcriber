"""Local IPC for ``wt trigger`` and single-instance lock (RF-31, RF-32, RF-33, RNF-26; T1.13).

- ``multiprocessing.connection`` with ``authkey`` (HMAC challenge; the key never travels).
- Messages **only** via ``send_bytes``/``recv_bytes`` with JSON: ``send()``/``recv()``
  deserialize pickle and are never used.
- Address: [L]/[M] ``AF_UNIX`` at ``<runtime_dir>/ipc.sock`` (a private, short temporary
  directory if the path exceeds 100 bytes); [W] ``AF_PIPE`` per user.
- Single instance without ``os.kill(pid, 0)`` (G17): whoever can listen owns it. [W] the 2nd
  ``Listener`` fails (CPython creates the pipe with ``FILE_FLAG_FIRST_PIPE_INSTANCE``); [L]/[M]
  an existing socket that does not respond to ``ping`` is orphaned and removed.
"""

from __future__ import annotations

import contextlib
import getpass
import json
import os
import re
import secrets
import signal
import stat
import tempfile
import threading
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from multiprocessing import AuthenticationError
from multiprocessing.connection import Client, Listener
from pathlib import Path
from typing import Any, Literal, Protocol

from whisper_transcriber.logging_setup import get_logger
from whisper_transcriber.paths import AppPaths, OSName, current_os, resolve_paths

log = get_logger("ipc")

PROTOCOL_VERSION = 1
MAX_MESSAGE = 4096
MAX_UNIX_PATH = 100
KEY_BYTES = 32

Handler = Callable[[dict[str, Any]], dict[str, Any]]


class AlreadyRunning(RuntimeError):
    """Another instance is already listening on the IPC address."""


class AppNotRunning(RuntimeError):
    """No ``wt run`` instance responded (``wt trigger`` exits with 2)."""


@dataclass(frozen=True, slots=True)
class IpcAddress:
    family: Literal["AF_UNIX", "AF_PIPE"]
    address: str


def _pipe_user() -> str:
    try:
        user = getpass.getuser()
    except (OSError, KeyError):
        user = os.environ.get("USERNAME", "user")
    return re.sub(r"[^A-Za-z0-9_.-]", "_", user) or "user"


def _fallback_socket() -> Path:
    uid = os.getuid() if hasattr(os, "getuid") else 0
    root = Path(tempfile.gettempdir())
    path = root / f"wt-{uid}" / "ipc.sock"
    if len(str(path).encode()) > MAX_UNIX_PATH:
        # macOS can supply a long per-user TMPDIR; POSIX /tmp keeps sun_path short.
        root = Path(os.sep).resolve() / "tmp"
        path = root / f"wt-{uid}" / "ipc.sock"
    return path


def _ensure_private_fallback(path: Path) -> None:
    if path != _fallback_socket():
        return
    parent = path.parent
    parent.mkdir(mode=0o700, exist_ok=True)
    details = parent.lstat()
    uid = os.getuid() if hasattr(os, "getuid") else None
    if (
        not stat.S_ISDIR(details.st_mode)
        or uid is None
        or details.st_uid != uid
        or stat.S_IMODE(details.st_mode) & 0o077
    ):
        raise PermissionError(f"IPC fallback directory is not private: {parent}")


def ipc_address(paths: AppPaths, os_name: OSName | None = None) -> IpcAddress:
    os_name = os_name or current_os()
    if os_name == "windows":
        return IpcAddress("AF_PIPE", rf"\\.\pipe\whisper-transcriber-{_pipe_user()}")
    path = str(paths.ipc_socket)
    if len(path.encode()) > MAX_UNIX_PATH:
        path = str(_fallback_socket())
    return IpcAddress("AF_UNIX", path)


# ------------------------------------------------------------------------ authkey
def _write_private(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0)
    fd = os.open(path, flags, 0o600)
    try:
        os.write(fd, data)
    finally:
        os.close(fd)
    if os.name == "posix":
        path.chmod(0o600)


def create_authkey(paths: AppPaths) -> bytes:
    """New key on each ``wt run`` (32 bytes, ``0600`` file)."""
    key = secrets.token_bytes(KEY_BYTES)
    _write_private(paths.ipc_key_file, key)
    return key


def read_authkey(paths: AppPaths) -> bytes:
    try:
        key = paths.ipc_key_file.read_bytes()
    except FileNotFoundError as exc:
        raise AppNotRunning("whisper-transcriber is not running (no IPC key)") from exc
    if len(key) != KEY_BYTES:
        raise AppNotRunning("invalid IPC key; restart `wt run`")
    return key


# ------------------------------------------------------------------------ mensagens
def encode(message: dict[str, Any]) -> bytes:
    return json.dumps(message, ensure_ascii=False).encode("utf-8")


def decode(data: bytes) -> dict[str, Any]:
    """Strict JSON; anything else (including pickle) is rejected."""
    message = json.loads(data.decode("utf-8"))
    if not isinstance(message, dict):
        raise TypeError("IPC message is not a JSON object")
    return message


class _IpcConnection(Protocol):
    def send_bytes(self, payload: bytes, /) -> None: ...

    def recv_bytes(self, limit: int, /) -> bytes: ...

    def poll(self, timeout: float, /) -> bool: ...

    def close(self) -> None: ...


def _request(conn: _IpcConnection, message: dict[str, Any], timeout_s: float) -> dict[str, Any]:
    conn.send_bytes(encode(message))
    if not conn.poll(timeout_s):
        raise TimeoutError("the app did not respond in time")
    return decode(conn.recv_bytes(MAX_MESSAGE))


def _connect(addr: IpcAddress, authkey: bytes) -> _IpcConnection:
    try:
        return Client(addr.address, family=addr.family, authkey=authkey)
    except (FileNotFoundError, ConnectionRefusedError) as exc:
        raise AppNotRunning("whisper-transcriber is not running") from exc
    except AuthenticationError as exc:
        raise AppNotRunning("IPC key mismatch; restart `wt run`") from exc
    except OSError as exc:
        raise AppNotRunning(f"failed to connect to app: {exc}") from exc


def send_action(
    action: str,
    *,
    paths: AppPaths | None = None,
    addr: IpcAddress | None = None,
    authkey: bytes | None = None,
    timeout_s: float = 2.0,
) -> dict[str, Any]:
    """Client for ``wt trigger``. ``AppNotRunning`` -> exit 2."""
    paths = paths or resolve_paths()
    addr = addr or ipc_address(paths)
    key = authkey if authkey is not None else read_authkey(paths)
    with closing(_connect(addr, key)) as conn:
        return _request(conn, {"v": PROTOCOL_VERSION, "action": action}, timeout_s)


# ------------------------------------------------------------------------ servidor
class IpcServer:
    def __init__(self, addr: IpcAddress, authkey: bytes, handler: Handler) -> None:
        self.addr = addr
        self.authkey = authkey
        self.handler = handler
        self._listener: Listener | None = None
        self._thread: threading.Thread | None = None
        self._closing = threading.Event()

    def start(self) -> None:
        if self.addr.family == "AF_UNIX":
            _ensure_private_fallback(Path(self.addr.address))
            self._recover_stale_socket()
        try:
            listener = Listener(self.addr.address, family=self.addr.family, authkey=self.authkey)
        except OSError as exc:
            if self.addr.family == "AF_PIPE":  # FILE_FLAG_FIRST_PIPE_INSTANCE detects the owner.
                raise AlreadyRunning("another instance is already running") from exc
            raise
        if self.addr.family == "AF_UNIX":
            Path(self.addr.address).chmod(0o600)
        self._listener = listener
        self._thread = threading.Thread(target=self._serve, name="ipc-server", daemon=True)
        self._thread.start()
        log.info("IPC listening (%s)", self.addr.family)

    def _recover_stale_socket(self) -> None:
        path = Path(self.addr.address)
        if not path.exists():
            return
        try:
            with Client(self.addr.address, family="AF_UNIX", authkey=self.authkey) as conn:
                _request(conn, {"v": PROTOCOL_VERSION, "action": "ping"}, 1.0)
        except AuthenticationError as exc:
            raise AlreadyRunning("another instance is already running") from exc
        except (OSError, EOFError, TimeoutError, ValueError, TypeError):
            log.info("removed stale IPC socket")
            with contextlib.suppress(FileNotFoundError):
                path.unlink()
            return
        raise AlreadyRunning("another instance is already running")

    def _serve(self) -> None:
        listener = self._listener
        if not (listener is not None):
            raise RuntimeError("invalid runtime state: expected listener is not None")
        while not self._closing.is_set():
            try:
                conn = listener.accept()  # The authkey HMAC challenge happens here.
            except AuthenticationError:
                log.warning("IPC connection rejected: invalid authkey")
                continue
            except (OSError, EOFError):
                if self._closing.is_set():
                    return
                continue
            with conn:
                if self._closing.is_set():
                    return
                self._handle(conn)

    def _handle(self, conn: _IpcConnection) -> None:
        try:
            if not conn.poll(2.0):
                return
            request = decode(conn.recv_bytes(MAX_MESSAGE))
            if request.get("v") != PROTOCOL_VERSION or not isinstance(request.get("action"), str):
                reply: dict[str, Any] = {"ok": False, "error": "invalid message"}
            elif request["action"] == "ping":
                reply = {"ok": True, **self.handler(request)}
            else:
                reply = self.handler(request)
        except (TypeError, ValueError, UnicodeDecodeError):
            reply = {"ok": False, "error": "message is not JSON"}
        except (OSError, EOFError):
            return
        except Exception as exc:
            log.exception("IPC handler failed")
            reply = {"ok": False, "error": type(exc).__name__}
        with contextlib.suppress(OSError):
            conn.send_bytes(encode(reply))

    def close(self) -> None:
        if self._listener is None:
            return
        self._closing.set()
        if self._thread is not None and self._thread.is_alive():
            # Wake a blocked accept(); closing the listener alone is insufficient on Windows.
            # Run on a daemon thread so close() never blocks if _serve already exited.
            def _wake() -> None:
                with contextlib.suppress(Exception):
                    Client(self.addr.address, family=self.addr.family, authkey=self.authkey).close()

            threading.Thread(target=_wake, name="wt-ipc-wake", daemon=True).start()
            self._thread.join(timeout=1.0)
        with contextlib.suppress(Exception):
            self._listener.close()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._listener = None
        if self.addr.family == "AF_UNIX":
            with contextlib.suppress(FileNotFoundError):
                Path(self.addr.address).unlink()


# ------------------------------------------------------------------------ sinais POSIX
def install_signal_handlers(trigger: Callable[[str], Any]) -> list[str]:
    """RF-33: ``SIGUSR1`` = dictate, ``SIGUSR2`` = ask (handler only enqueues)."""
    installed: list[str] = []
    for name, action in (("SIGUSR1", "dictate"), ("SIGUSR2", "ask")):
        signum = getattr(signal, name, None)
        if signum is None:
            continue

        def handler(_signum: int, _frame: Any, action: str = action) -> None:
            trigger(action)

        signal.signal(signum, handler)
        installed.append(name)
    return installed


def write_pid_file(paths: AppPaths) -> Path:
    """PID only for the ``send_signal.sh`` fast path; never used to check liveness."""
    paths.pid_file.parent.mkdir(parents=True, exist_ok=True)
    paths.pid_file.write_text(str(os.getpid()), encoding="ascii")
    return paths.pid_file


def remove_runtime_files(paths: AppPaths) -> None:
    for path in (paths.pid_file, paths.ipc_key_file):
        with contextlib.suppress(FileNotFoundError):
            path.unlink()


def file_mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def start_server(paths: AppPaths, handler: Handler, *, os_name: OSName | None = None) -> IpcServer:
    """Start the single-instance server; raises ``AlreadyRunning`` if another responds.

    Probes first (``ping`` with the current key) so we don't overwrite a live instance's
    key; if we still lose the race, restores the previous key.
    """
    addr = ipc_address(paths, os_name)
    try:
        send_action("ping", paths=paths, addr=addr, timeout_s=1.0)
    except (AppNotRunning, TimeoutError, TypeError, ValueError, EOFError):
        pass
    else:
        raise AlreadyRunning("another instance is already running")
    previous = paths.ipc_key_file.read_bytes() if paths.ipc_key_file.exists() else None
    key = create_authkey(paths)
    server = IpcServer(addr, key, handler)
    try:
        server.start()
    except AlreadyRunning:
        if previous is not None:
            _write_private(paths.ipc_key_file, previous)
        raise
    return server
