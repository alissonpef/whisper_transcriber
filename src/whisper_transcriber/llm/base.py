"""LLM contracts (Section 5.6)."""

from __future__ import annotations

import threading
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

BackendName = Literal["local", "gemini"]


@dataclass(frozen=True, slots=True)
class ChatMessage:
    role: Literal["system", "user", "assistant"]
    content: str


class LLMError(Exception):
    """Generic LLM backend error."""


class RateLimited(LLMError):
    """HTTP 429 / RESOURCE_EXHAUSTED."""


class BackendUnavailable(LLMError):
    """Backend missing model, missing key, offline, or missing installed dependency."""


class LLMClient(Protocol):
    @property
    def name(self) -> BackendName: ...

    @property
    def is_cloud(self) -> bool: ...

    def available(self) -> bool: ...

    def stream(
        self,
        messages: Sequence[ChatMessage],
        *,
        max_tokens: int,
        temperature: float,
        cancel: threading.Event,
    ) -> Iterator[str]: ...
