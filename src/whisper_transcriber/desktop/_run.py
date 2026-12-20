"""External binary execution (injectable in tests)."""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Callable, Sequence
from typing import Any

Runner = Callable[..., "subprocess.CompletedProcess[str]"]
Which = Callable[[str], "str | None"]

DEFAULT_TIMEOUT_S = 2.0


def default_runner(cmd: Sequence[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
    kwargs.setdefault("timeout", DEFAULT_TIMEOUT_S)
    kwargs.setdefault("text", True)
    check = kwargs.pop("check", False)
    return subprocess.run(list(cmd), check=check, **kwargs)  # noqa: S603 (fixed binaries, no shell)


def default_which(name: str) -> str | None:
    return shutil.which(name)
