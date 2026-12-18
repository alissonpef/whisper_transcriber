"""LLM routing local | gemini | auto with privacy guard (RF-18, RF-19).

Rules:

- offline: cloud is never used (or considered).
- ``local``: only the local LLM.
- ``gemini``/``auto``: cloud if the client exists (key, online), is not in cooldown, and the
  content is allowed to leave the machine; otherwise, local. With explicit ``gemini``, the
  privacy guard still applies: anything that cannot go to the cloud is answered locally.
- Content for the cloud: a secret in the question or clipboard always blocks it (with
  ``privacy.block_secrets``); clipboard only goes with ``cloud_clipboard = "always"``, or with
  ``"confirm"`` when the user confirms.
- Cloud failure (429, network, timeout) **before the first token**: the same question goes to
  local. 429 and network errors put the cloud in cooldown (``cooldown_after_429_s``).
- Logs record the backend and block reason (``cloud_blocked=secret``), never the text.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from http import HTTPStatus
from typing import Literal

from whisper_transcriber.llm.base import (
    BackendName,
    BackendUnavailable,
    ChatMessage,
    LLMClient,
    LLMError,
    RateLimited,
)
from whisper_transcriber.llm.privacy import find_secrets
from whisper_transcriber.logging_setup import get_logger

log = get_logger(__name__)

RouteMode = Literal["local", "gemini", "auto"]
CloudBlock = Literal["offline", "no_client", "cooldown", "secret", "clipboard", "not_confirmed"]


@dataclass(slots=True)
class RoutePlan:
    """Attempt order of backends for a question."""

    candidates: list[LLMClient]
    cloud_blocked: CloudBlock | None = None
    secrets: list[str] = field(default_factory=list)  # Secret types, never their contents.


@dataclass(frozen=True, slots=True)
class StreamParameters:
    """Generation controls shared across fallback attempts."""

    max_tokens: int
    temperature: float
    cancel: threading.Event


@dataclass(slots=True)
class RouterPolicy:
    offline: bool = False
    cloud_clipboard: str = "never"
    block_secrets: bool = True
    cooldown_s: float = 60.0
    confirm: Callable[[], bool] | None = None
    clock: Callable[[], float] = time.monotonic


class RoutedAnswer:
    """Iterable of text deltas; ``backend`` indicates which backend actually answered."""

    def __init__(
        self,
        router: LLMRouter,
        plan: RoutePlan,
        messages: Sequence[ChatMessage],
        parameters: StreamParameters,
    ) -> None:
        self.plan = plan
        self.backend: BackendName | None = None
        self.fell_back = False
        self._router = router
        self._messages = list(messages)
        self._parameters = parameters

    @property
    def cloud_blocked(self) -> CloudBlock | None:
        return self.plan.cloud_blocked

    def __iter__(self) -> Iterator[str]:
        last_error: LLMError | None = None
        for index, client in enumerate(self.plan.candidates):
            produced = False
            self.backend = client.name
            self.fell_back = index > 0
            try:
                for delta in client.stream(
                    self._messages,
                    max_tokens=self._parameters.max_tokens,
                    temperature=self._parameters.temperature,
                    cancel=self._parameters.cancel,
                ):
                    produced = True
                    yield delta
            except LLMError as exc:
                if client.is_cloud:
                    self._router.cloud_failed(exc)
                if (
                    produced
                    or index + 1 == len(self.plan.candidates)
                    or self._parameters.cancel.is_set()
                ):
                    raise
                log.warning(
                    "LLM %s failed (%s); falling back to %s",
                    client.name,
                    type(exc).__name__,
                    self.plan.candidates[index + 1].name,
                )
                last_error = exc
            else:
                return
        raise BackendUnavailable("no LLM available") from last_error


class LLMRouter:
    def __init__(
        self,
        *,
        mode: RouteMode,
        local: LLMClient | None,
        cloud: LLMClient | None,
        policy: RouterPolicy | None = None,
    ) -> None:
        policy = policy or RouterPolicy()
        self.mode = mode
        self.local = local
        self.cloud = None if policy.offline else cloud
        self.offline = policy.offline
        self.cloud_clipboard = policy.cloud_clipboard
        self.block_secrets = policy.block_secrets
        self.cooldown_s = policy.cooldown_s
        self.confirm = policy.confirm
        self._clock = policy.clock
        self._cloud_until = 0.0
        self._lock = threading.Lock()

    def cloud_failed(self, exc: LLMError) -> None:
        """429 and network failures pause the cloud; request errors (4xx) do not."""
        if isinstance(exc, RateLimited) or _is_transport(exc):
            with self._lock:
                self._cloud_until = self._clock() + self.cooldown_s
            log.info("cloud in cooldown for %.0f s (%s)", self.cooldown_s, type(exc).__name__)

    def cloud_cooling_down(self) -> bool:
        with self._lock:
            return self._clock() < self._cloud_until

    def has_local(self) -> bool:
        return self.local is not None and self.local.available()

    def has_cloud(self) -> bool:
        return self.cloud is not None and self.cloud.available()

    def _cloud_block(
        self, question: str, clipboard: str | None
    ) -> tuple[CloudBlock | None, list[str]]:
        blocked: CloudBlock | None = None
        if self.offline:
            blocked = "offline"
        elif not self.has_cloud():
            blocked = "no_client"
        elif self.cloud_cooling_down():
            blocked = "cooldown"
        if blocked is not None:
            return blocked, []
        secrets = find_secrets(question) + find_secrets(clipboard) if self.block_secrets else []
        if secrets:
            return "secret", sorted(set(secrets))
        if clipboard and clipboard.strip():
            if self.cloud_clipboard == "always":
                return None, []
            if self.cloud_clipboard == "confirm":
                confirmed = self.confirm is not None and self.confirm()
                return (None, []) if confirmed else ("not_confirmed", [])
            return "clipboard", []
        return None, []

    def plan(self, question: str, clipboard: str | None = None) -> RoutePlan:
        backend = self.local
        local = [backend] if backend is not None and self.has_local() else []
        if self.mode == "local":
            return RoutePlan(local)
        blocked, secrets = self._cloud_block(question, clipboard)
        if blocked is not None or self.cloud is None:
            return RoutePlan(local, cloud_blocked=blocked, secrets=secrets)
        return RoutePlan([self.cloud, *local])

    def stream(
        self,
        messages: Sequence[ChatMessage],
        *,
        question: str,
        clipboard: str | None = None,
        parameters: StreamParameters,
    ) -> RoutedAnswer:
        plan = self.plan(question, clipboard)
        first = plan.candidates[0].name if plan.candidates else "none"
        log.info(
            "ask: backend=%s cloud_blocked=%s secrets=%s clipboard=%s",
            first,
            plan.cloud_blocked or "-",
            ",".join(plan.secrets) or "-",
            bool(clipboard and clipboard.strip()),
        )
        if not plan.candidates:
            raise BackendUnavailable(_unavailable_message(self, plan))
        return RoutedAnswer(self, plan, messages, parameters)


def _is_transport(exc: LLMError) -> bool:
    # HTTP 4xx errors are request failures; timeouts, connection errors and 5xx indicate downtime.
    cause = exc.__cause__
    code = getattr(cause, "code", None)
    return not (
        isinstance(code, int) and HTTPStatus.BAD_REQUEST <= code < HTTPStatus.INTERNAL_SERVER_ERROR
    )


def _unavailable_message(router: LLMRouter, plan: RoutePlan) -> str:
    if router.mode == "local" or plan.cloud_blocked in (None, "offline", "no_client"):
        return "Local LLM unavailable: install the `llm` extra or configure Gemini"
    reasons = {
        "secret": "content appears to contain a secret",
        "clipboard": "clipboard is not sent to the cloud (privacy.cloud_clipboard)",
        "not_confirmed": "sending clipboard to the cloud was not confirmed",
        "cooldown": "the cloud is in cooldown after an error",
    }
    return f"No local LLM and {reasons.get(plan.cloud_blocked or '', 'the cloud was blocked')}"
