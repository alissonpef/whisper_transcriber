"""Gemini / Gemma backend via ``google-genai`` with quota and key rotation support.

- ``google.genai`` is only imported inside :class:`GeminiClient` and :func:`list_gemini_models`.
- When a :class:`GeminiQuotaTracker` is provided (or multiple keys exist), 429/404 errors before
  the first token automatically rotate to the next free ``(key, model)`` pair.
- Without a tracker (e.g., isolated unit tests), 429 raises :class:`RateLimited` on the 1st
  attempt and 404 falls back once to ``fallback_model``.
- Keys come only from environment variables (``GEMINI_API_KEY``, ``GEMINI_API_KEYS``,
  ``GEMINI_API_KEY_1..10``, ``GOOGLE_API_KEY``); never from TOML or in logs.
"""

from __future__ import annotations

import importlib
import os
import sys
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from http import HTTPStatus
from typing import Any

from whisper_transcriber.config import LlmGemini
from whisper_transcriber.llm.base import (
    BackendName,
    BackendUnavailable,
    ChatMessage,
    LLMError,
    RateLimited,
)
from whisper_transcriber.llm.quota import (
    GEMINI_QUOTAS,
    GeminiQuotaTracker,
    QuotaCandidate,
    api_keys_from_env,
    display_name_for,
    is_allowed_gemini_model,
    key_label,
)
from whisper_transcriber.logging_setup import get_logger, redacted_exception

log = get_logger(__name__)

FALLBACK_KEY_ENV = "GOOGLE_API_KEY"
RATE_LIMIT_STATUS = "RESOURCE_EXHAUSTED"


def api_key_from_env(cfg: LlmGemini, env: Mapping[str, str] | None = None) -> str | None:
    env = os.environ if env is None else env
    for name in (cfg.api_key_env, FALLBACK_KEY_ENV):
        value = env.get(name, "").strip() if name else ""
        if value:
            return value
    keys = api_keys_from_env(cfg.api_key_env, env)
    return keys[0] if keys else None


def all_api_keys_from_env(cfg: LlmGemini, env: Mapping[str, str] | None = None) -> list[str]:
    return api_keys_from_env(cfg.api_key_env, env)


def _import_genai() -> tuple[Any, Any, Any]:
    try:
        importlib.import_module("google.genai")
        genai = sys.modules["google.genai"]
        _genai_module = importlib.import_module("google.genai")
        errors = _genai_module.errors
        types = _genai_module.types
    except ImportError as exc:
        raise BackendUnavailable(
            "google-genai is not installed: run `uv sync --locked --extra cloud`"
        ) from exc
    return genai, types, errors


def to_gemini(
    messages: Sequence[ChatMessage], *, fold_system: bool = False
) -> tuple[str | None, list[dict[str, Any]]]:
    """``system`` becomes ``system_instruction`` (or prefix on the 1st ``user`` turn for Gemma)."""
    system = "\n\n".join(m.content for m in messages if m.role == "system") or None
    contents: list[dict[str, Any]] = [
        {"role": "model" if m.role == "assistant" else "user", "parts": [{"text": m.content}]}
        for m in messages
        if m.role != "system"
    ]
    if fold_system and system and contents:
        first_text = contents[0]["parts"][0]["text"]
        contents[0]["parts"][0]["text"] = f"{system}\n\n{first_text}"
        return None, contents
    return system, contents


def _is_rate_limit(exc: Any) -> bool:
    return (
        getattr(exc, "code", None) == HTTPStatus.TOO_MANY_REQUESTS
        or getattr(exc, "status", None) == RATE_LIMIT_STATUS
    )


def _estimate_tokens(messages: Sequence[ChatMessage]) -> int:
    chars = sum(len(m.content) for m in messages)
    return max(32, chars // 4 + 32)


@dataclass(frozen=True, slots=True)
class _Attempt:
    candidate: QuotaCandidate
    next_candidate: QuotaCandidate | None
    pool: Sequence[str]
    produced: bool


@dataclass(slots=True)
class _ResponseProgress:
    produced: bool = False


def _response_text(
    response: Any, cancel: threading.Event, progress: _ResponseProgress
) -> Iterator[str]:
    try:
        for chunk in response:
            if cancel.is_set():
                return
            text = getattr(chunk, "text", None)
            if text:
                progress.produced = True
                yield text
    finally:
        close = getattr(response, "close", None)
        if callable(close):
            close()


@dataclass(slots=True)
class GeminiServices:
    tracker: GeminiQuotaTracker | None = None
    models_provider: Callable[[], Sequence[str]] | None = None
    on_event: Callable[[str, str], None] | None = None


class GeminiClient:
    name: BackendName = "gemini"
    is_cloud = True

    def __init__(
        self,
        cfg: LlmGemini,
        *,
        api_keys: Sequence[str],
        offline: bool = False,
        genai_loader: Callable[[], tuple[Any, Any, Any]] = _import_genai,
        services: GeminiServices | None = None,
    ) -> None:
        if offline:  # Enforce offline mode even when constructed directly.
            raise BackendUnavailable("offline mode: Gemini disabled")
        self.cfg = cfg
        self.offline = offline
        keys = [k.strip() for k in api_keys if k and k.strip()]
        self._keys = keys
        self._api_key = keys[0] if keys else ""
        self._loader = genai_loader
        services = services or GeminiServices()
        self._tracker = services.tracker
        self._models_provider = services.models_provider
        self._on_event = services.on_event
        self._clients: dict[str, Any] = {}
        self._lock = threading.Lock()

    def available(self) -> bool:
        return self.cfg.enabled and not self.offline and bool(self._keys)

    def _get_client(self, api_key: str) -> tuple[Any, Any, Any]:
        genai, types, errors = self._loader()
        with self._lock:
            client = self._clients.get(api_key)
            if client is None:
                options = types.HttpOptions(
                    timeout=int(self.cfg.timeout_s * 1000),  # milissegundos
                    retry_options=types.HttpRetryOptions(attempts=1),
                )
                client = genai.Client(api_key=api_key, http_options=options)
                self._clients[api_key] = client
        return client, types, errors

    def _notify(self, kind: str, message: str) -> None:
        if self._on_event is not None:
            try:
                self._on_event(kind, message)
            except Exception:
                log.debug("Gemini event callback failed", exc_info=True)

    def _candidate_pool(self, est_tokens: int) -> tuple[list[QuotaCandidate], list[str]]:
        if self._tracker is None:
            models = [self.cfg.model]
            if self.cfg.fallback_model and self.cfg.fallback_model != self.cfg.model:
                models.append(self.cfg.fallback_model)
            # Without a tracker, try each model once when a model returns 404.
            return [QuotaCandidate(0, self._api_key, m) for m in models], models

        pool = list(self._models_provider() if self._models_provider is not None else ())
        if not pool:
            pool = [spec.model for spec in GEMINI_QUOTAS]
        if self.cfg.model and self.cfg.model not in pool:
            pool.insert(0, self.cfg.model)
        if (
            self.cfg.fallback_model
            and self.cfg.fallback_model not in pool
            and is_allowed_gemini_model(self.cfg.fallback_model)
        ):
            pool.append(self.cfg.fallback_model)
        if not getattr(self.cfg, "auto_rotate", True):
            pool = [self.cfg.model]
        candidates = self._tracker.build_candidates(
            self.cfg.model, pool, self._keys, est_tokens=est_tokens
        )
        return candidates, pool

    def _exhausted_message(self, pool: Sequence[str]) -> str:
        if not (self._tracker is not None):
            raise RuntimeError("invalid runtime state: expected self._tracker is not None")
        wait_s, daily = self._tracker.min_wait_seconds(pool, self._keys)
        if daily:
            return "Daily Gemini quota exhausted across all available keys"
        if wait_s > 0:
            return f"Gemini per-minute limit reached — wait ~{wait_s}s"
        return "Gemini quota temporarily exhausted"

    def _handle_api_error(self, exc: Exception, attempt: _Attempt) -> bool:
        cand = attempt.candidate
        if _is_rate_limit(exc):
            if self._tracker is not None and not attempt.produced:
                self._tracker.record_rate_limit(cand.key, cand.model, message=str(exc))
                if attempt.next_candidate is not None:
                    log.warning(
                        "Gemini 429 on %s (%s); rotating",
                        cand.model,
                        key_label(cand.key_index, cand.key),
                    )
                    return True
                msg = self._exhausted_message(attempt.pool)
                self._notify("exhausted", msg)
                raise RateLimited(msg) from exc
            raise RateLimited(f"Gemini 429 ({cand.model})") from exc
        if (
            getattr(exc, "code", None) == HTTPStatus.NOT_FOUND
            and not attempt.produced
            and attempt.next_candidate is not None
        ):
            log.warning(
                "Gemini: model %s unavailable (404); trying %s",
                cand.model,
                attempt.next_candidate.model,
            )
            return False
        raise LLMError(f"Gemini {getattr(exc, 'code', '?')} ({cand.model})") from exc

    def _prepare_generation(
        self,
        cand: QuotaCandidate,
        messages: Sequence[ChatMessage],
        max_tokens: int,
        temperature: float,
        rotated: bool,
    ) -> tuple[Any, Any, Any, Any]:
        client, types, errors = self._get_client(cand.key)
        system, contents = to_gemini(messages, fold_system=cand.model.lower().startswith("gemma"))
        config = types.GenerateContentConfig(
            system_instruction=system,
            max_output_tokens=max_tokens,
            temperature=temperature,
        )
        if self._tracker is not None:
            self._tracker.record_request(
                cand.key, cand.model, est_tokens=_estimate_tokens(messages)
            )
            if rotated or cand.model != self.cfg.model or cand.key_index > 0:
                suffix = f" ({key_label(cand.key_index, cand.key)})" if len(self._keys) > 1 else ""
                self._notify("rotated", f"Switched to {display_name_for(cand.model)}{suffix}")
        return client, errors, contents, config

    def stream(
        self,
        messages: Sequence[ChatMessage],
        *,
        max_tokens: int,
        temperature: float,
        cancel: threading.Event,
    ) -> Iterator[str]:
        if not self.available():
            raise BackendUnavailable("Gemini missing key, disabled, or offline")

        est_tokens = _estimate_tokens(messages)
        candidates, pool = self._candidate_pool(est_tokens)
        if not candidates and self._tracker is not None:
            msg = self._exhausted_message(pool)
            self._notify("exhausted", msg)
            raise RateLimited(msg)

        rotated_reason = bool(
            self._tracker is not None and candidates and candidates[0].model != self.cfg.model
        )

        for attempt, cand in enumerate(candidates):
            client, errors, contents, config = self._prepare_generation(
                cand, messages, max_tokens, temperature, rotated_reason
            )
            rotated_reason = False

            progress = _ResponseProgress()
            try:
                response = client.models.generate_content_stream(
                    model=cand.model, contents=contents, config=config
                )
                yield from _response_text(response, cancel, progress)
            except errors.APIError as exc:
                following = candidates[attempt + 1] if attempt + 1 < len(candidates) else None
                rotated_reason = self._handle_api_error(
                    exc, _Attempt(cand, following, pool, progress.produced)
                )
                continue
            except LLMError:
                raise
            except Exception as exc:  # SDK failures can include network and response errors.
                raise LLMError(f"Gemini failed: {type(exc).__name__}") from exc
            else:
                return


def build_gemini(
    cfg: Any,
    env: Mapping[str, str] | None = None,
    *,
    tracker: GeminiQuotaTracker | None = None,
    models_provider: Callable[[], Sequence[str]] | None = None,
    on_event: Callable[[str, str], None] | None = None,
    **kwargs: Any,
) -> GeminiClient | None:
    """Gemini client, or ``None`` if offline, disabled, or missing key (rule 5)."""
    if cfg.privacy.offline or not cfg.llm.gemini.enabled:
        return None
    keys = all_api_keys_from_env(cfg.llm.gemini, env)
    if not keys:
        return None
    return GeminiClient(
        cfg.llm.gemini,
        api_keys=keys,
        offline=False,
        services=GeminiServices(tracker, models_provider, on_event),
        **kwargs,
    )


def list_gemini_models(
    cfg: Any, env: Mapping[str, str] | None = None, *, genai_loader: Any = _import_genai
) -> list[str]:
    """Allowed models (Hydrogen, Flash, Flash-Lite, and Gemma) visible to the key.

    Raises :class:`BackendUnavailable` if missing key/SDK/offline, and ``LLMError`` if the
    query fails.
    """
    if cfg.privacy.offline or not cfg.llm.gemini.enabled:
        raise BackendUnavailable("Gemini disabled or offline mode")
    keys = all_api_keys_from_env(cfg.llm.gemini, env)
    if not keys:
        raise BackendUnavailable("missing Gemini key")
    genai, types, _ = genai_loader()
    last_exc: Exception | None = None
    for key in keys:
        try:
            options = types.HttpOptions(
                timeout=int(cfg.llm.gemini.timeout_s * 1000),
                retry_options=types.HttpRetryOptions(attempts=1),
            )
            client = genai.Client(api_key=key, http_options=options)
            names: list[str] = []
            for model in client.models.list():
                actions = getattr(model, "supported_actions", None) or []
                if "generateContent" not in actions:
                    continue
                name = str(getattr(model, "name", "")).removeprefix("models/")
                if is_allowed_gemini_model(name) and name not in names:
                    names.append(name)
            return sorted(names)
        except Exception as exc:  # Keep Gemini catalog lookup failures inside this boundary.
            log.debug(
                "Gemini catalog lookup failed (%s)",
                type(exc).__name__,
                exc_info=redacted_exception(exc),
            )
            last_exc = exc
    raise LLMError(f"could not list Gemini models: {type(last_exc).__name__}") from last_exc
