"""Quota tracking and automatic rotation of Gemini/Gemma models and keys.

Based on the limits in ``docs/gemini.md`` (RPM, TPM, RPD) for the allowed model families
(Hydrogen, Gemini Flash, Gemini Flash Lite, and Gemma). Supports multiple keys via
``GEMINI_API_KEYS``, ``GEMINI_API_KEY``, ``GEMINI_API_KEY_1..10``, and ``GOOGLE_API_KEY``,
persisting only numeric counters and local timestamps (never text or keys).
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from whisper_transcriber.logging_setup import get_logger

log = get_logger("llm.quota")

DEFAULT_KEY_ENV = "GEMINI_API_KEY"
FALLBACK_KEY_ENV = "GOOGLE_API_KEY"
KEYS_LIST_ENV = "GEMINI_API_KEYS"
MAX_NUMBERED_KEYS = 10

_ALLOWED_EXACT_FAMILIES = ("hydrogen", "flash", "gemma")
_BLOCKED_TOKENS = (
    "tts",
    "image",
    "live",
    "native-audio",
    "embedding",
    "transcribe",
    "research",
    "robotics",
    "computer-use",
    "nano-banana",
    "lyria",
    "decision",
    "neon",
    "carbon",
    "argon",
    "pro",
)


@dataclass(frozen=True, slots=True)
class ModelQuotaSpec:
    model: str
    display_name: str
    rpm: int
    tpm: int
    rpd: int
    tier_summary: str


GEMINI_QUOTAS: tuple[ModelQuotaSpec, ...] = (
    # 1. Flash-Lite (melhor -> pior)
    ModelQuotaSpec(
        "gemini-3.5-flash-lite",
        "Gemini 3.5 Flash-Lite",
        rpm=15,
        tpm=250_000,
        rpd=500,
        tier_summary="Primary Flash-Lite · 15 req/min · 500/day",
    ),
    ModelQuotaSpec(
        "gemini-3.1-flash-lite",
        "Gemini 3.1 Flash-Lite",
        rpm=15,
        tpm=250_000,
        rpd=500,
        tier_summary="Mid-tier Flash-Lite · 15 req/min · 500/day",
    ),
    ModelQuotaSpec(
        "gemini-2.5-flash-lite",
        "Gemini 2.5 Flash-Lite",
        rpm=10,
        tpm=250_000,
        rpd=20,
        tier_summary="Flash-Lite 2.5 · 10 req/min · 20/day",
    ),
    # 2. Hydrogen
    ModelQuotaSpec(
        "gemini-4-hydrogen",
        "Gemini 4 Hydrogen",
        rpm=5,
        tpm=250_000,
        rpd=20,
        tier_summary="Hydrogen · high quality · 5 req/min · 20/day",
    ),
    # 3. Flash (melhor -> pior)
    ModelQuotaSpec(
        "gemini-3.8-flash",
        "Gemini 3.8 Flash",
        rpm=5,
        tpm=250_000,
        rpd=20,
        tier_summary="Latest Flash · 5 req/min · 20/day",
    ),
    ModelQuotaSpec(
        "gemini-3.6-flash",
        "Gemini 3.6 Flash",
        rpm=5,
        tpm=250_000,
        rpd=20,
        tier_summary="Mid-tier Flash · 5 req/min · 20/day",
    ),
    ModelQuotaSpec(
        "gemini-3-flash",
        "Gemini 3 Flash",
        rpm=5,
        tpm=250_000,
        rpd=20,
        tier_summary="Base Flash · 5 req/min · 20/day",
    ),
    # 4. Gemma (melhor -> pior)
    ModelQuotaSpec(
        "gemma-4-31b-it",
        "Gemma 4 31B",
        rpm=30,
        tpm=16_000,
        rpd=14_400,
        tier_summary="Dense Gemma 31B · 30 req/min · 14.4k/day",
    ),
    ModelQuotaSpec(
        "gemma-4-26b-a4b-it",
        "Gemma 4 26B",
        rpm=30,
        tpm=16_000,
        rpd=14_400,
        tier_summary="MoE Gemma 26B · 30 req/min · 14.4k/day",
    ),
)

QUOTA_BY_MODEL: dict[str, ModelQuotaSpec] = {spec.model: spec for spec in GEMINI_QUOTAS}
DEFAULT_QUOTA = ModelQuotaSpec("unknown", "Gemini", rpm=5, tpm=100_000, rpd=20, tier_summary="")


def quota_for(model: str) -> ModelQuotaSpec:
    if model in QUOTA_BY_MODEL:
        return QUOTA_BY_MODEL[model]
    lower = model.lower()
    if "gemma" in lower:
        return ModelQuotaSpec(model, model, rpm=30, tpm=16_000, rpd=14_400, tier_summary="")
    if "flash-lite" in lower:
        return ModelQuotaSpec(model, model, rpm=15, tpm=250_000, rpd=500, tier_summary="")
    return ModelQuotaSpec(model, model, rpm=5, tpm=250_000, rpd=20, tier_summary="")


def display_name_for(model: str) -> str:
    spec = QUOTA_BY_MODEL.get(model)
    if spec is not None:
        return spec.display_name
    parts = model.replace("-it", "").replace("-a4b", "").split("-")
    pretty = []
    for part in parts:
        if part in {"gemini", "gemma", "flash", "lite", "hydrogen"}:
            pretty.append(part.capitalize())
        else:
            pretty.append(part.upper() if part.endswith("b") and part[:-1].isdigit() else part)
    return " ".join(pretty)


def is_allowed_gemini_model(name: str) -> bool:
    """Accept only text models from the Hydrogen, Flash, Flash-Lite, and Gemma families."""
    lower = name.lower().removeprefix("models/")
    if not (lower.startswith("gemini") or lower.startswith("gemma")):
        return False
    if any(tok in lower for tok in _BLOCKED_TOKENS):
        return False
    # Gemini 2 Flash / 2 Flash Lite have a 0/0/0 quota in docs/gemini.md.
    if lower.startswith("gemini-2-") or lower.startswith("gemini-2.0-"):
        return False
    return any(fam in lower for fam in _ALLOWED_EXACT_FAMILIES)


def api_keys_from_env(
    primary_env: str = DEFAULT_KEY_ENV,
    env: Mapping[str, str] | None = None,
) -> list[str]:
    """Extract all unique keys configured in the environment (never written to disk)."""
    environ = os.environ if env is None else env
    keys: list[str] = []

    def add(raw: str) -> None:
        token = raw.strip()
        if token and token not in keys:
            keys.append(token)

    if primary_env:
        add(environ.get(primary_env, ""))
    multi = environ.get(KEYS_LIST_ENV, "")
    if multi:
        for chunk in multi.replace(";", ",").split(","):
            add(chunk)
    for idx in range(1, MAX_NUMBERED_KEYS + 1):
        add(environ.get(f"{DEFAULT_KEY_ENV}_{idx}", ""))
    add(environ.get(FALLBACK_KEY_ENV, ""))
    return keys


def key_label(index: int, key: str) -> str:
    visible_suffix_length = 4
    suffix = key[-visible_suffix_length:] if len(key) >= visible_suffix_length else "****"
    return f"Key #{index + 1} (…{suffix})"


def _key_id(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]


def _pacific_day(now_ts: float) -> str:
    try:
        tz: timezone | ZoneInfo = ZoneInfo("America/Los_Angeles")
    except ZoneInfoNotFoundError:
        tz = timezone(timedelta(hours=-8))
    return datetime.fromtimestamp(now_ts, tz=tz).strftime("%Y-%m-%d")


@dataclass(frozen=True, slots=True)
class QuotaCandidate:
    key_index: int
    key: str
    model: str


@dataclass(frozen=True, slots=True)
class ModelUsageSummary:
    model: str
    display_name: str
    rpm_used: int
    rpm_limit: int
    rpd_used: int
    rpd_limit: int
    wait_s: int
    exhausted_day: bool

    @property
    def available(self) -> bool:
        return not self.exhausted_day and self.wait_s <= 0

    def menu_badge(self) -> str:
        if self.exhausted_day:
            return "daily quota exhausted"
        if self.wait_s > 0:
            return f"wait {self.wait_s}s"
        rem_day = max(0, self.rpd_limit - self.rpd_used)
        return f"{rem_day}/{self.rpd_limit} day"


class GeminiQuotaTracker:
    """Track per-minute/day usage for each (key, model) pair and build rotation order."""

    def __init__(
        self,
        state_file: Path | None = None,
        *,
        clock: Callable[[], float] = time.time,
        cooldown_s: float = 65.0,
    ) -> None:
        self._state_file = state_file
        self._clock = clock
        self._cooldown_s = cooldown_s
        self._lock = threading.Lock()
        self._day = _pacific_day(self._clock())
        # slot key: f"{key_id}:{model}" -> dict
        self._slots: dict[str, dict[str, Any]] = {}
        self._load()

    def _roll_day_if_needed(self, now: float) -> bool:
        today = _pacific_day(now)
        if today == self._day:
            return False
        self._day = today
        self._slots.clear()
        return True

    def _slot(self, key: str, model: str, now: float) -> dict[str, Any]:
        self._roll_day_if_needed(now)
        sid = f"{_key_id(key)}:{model}"
        slot = self._slots.get(sid)
        if slot is None:
            slot = {
                "hits": [],  # Request timestamps from the last 60 seconds.
                "tokens": [],  # list[tuple[float, int]]
                "rpd": 0,
                "cooldown_until": 0.0,
                "exhausted_day": False,
            }
            self._slots[sid] = slot
        cutoff = now - 60.0
        slot["hits"] = [t for t in slot["hits"] if t > cutoff]
        slot["tokens"] = [[t, tok] for t, tok in slot["tokens"] if t > cutoff]
        if slot["cooldown_until"] and now >= slot["cooldown_until"]:
            slot["cooldown_until"] = 0.0
        return slot

    def _load(self) -> None:
        if self._state_file is None or not self._state_file.is_file():
            return
        try:
            raw = json.loads(self._state_file.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            return
        if not isinstance(raw, dict):
            return
        now = self._clock()
        if raw.get("day") != _pacific_day(now):
            return
        slots = raw.get("slots")
        if isinstance(slots, dict):
            self._day = str(raw["day"])
            self._slots = slots

    def _save(self) -> None:
        if self._state_file is None:
            return
        try:
            self._state_file.parent.mkdir(parents=True, exist_ok=True)
            payload = {"day": self._day, "slots": self._slots}
            self._state_file.write_text(json.dumps(payload), encoding="utf-8")
        except OSError:
            log.debug("failed to save gemini_quota.json", exc_info=True)

    def reset(self) -> None:
        with self._lock:
            self._day = _pacific_day(self._clock())
            self._slots.clear()
            self._save()

    def record_request(self, key: str, model: str, *, est_tokens: int = 250) -> None:
        with self._lock:
            now = self._clock()
            slot = self._slot(key, model, now)
            slot["hits"].append(now)
            slot["tokens"].append([now, max(1, int(est_tokens))])
            slot["rpd"] = int(slot["rpd"]) + 1
            spec = quota_for(model)
            if slot["rpd"] >= spec.rpd:
                slot["exhausted_day"] = True
            self._save()

    def record_rate_limit(self, key: str, model: str, *, message: str = "") -> None:
        """Record 429: pause for the minute (or full day if the message indicates daily quota)."""
        lower = message.lower()
        is_daily = any(tok in lower for tok in ("perday", "per_day", "daily", "rpd"))
        with self._lock:
            now = self._clock()
            slot = self._slot(key, model, now)
            spec = quota_for(model)
            if is_daily or slot["rpd"] >= max(1, spec.rpd - 1):
                slot["exhausted_day"] = True
                slot["rpd"] = max(int(slot["rpd"]), spec.rpd)
            else:
                slot["cooldown_until"] = now + self._cooldown_s
            self._save()

    def slot_available(
        self, key: str, model: str, *, est_tokens: int = 250
    ) -> tuple[bool, int, bool]:
        """Return ``(available, wait_s, exhausted_day)``."""
        with self._lock:
            now = self._clock()
            slot = self._slot(key, model, now)
            spec = quota_for(model)
            if slot["exhausted_day"] or int(slot["rpd"]) >= spec.rpd:
                return False, 0, True
            if slot["cooldown_until"] > now:
                return False, max(1, int(slot["cooldown_until"] - now + 0.99)), False
            if len(slot["hits"]) >= spec.rpm:
                oldest = float(slot["hits"][0])
                wait = max(1, int((oldest + 60.0) - now + 0.99))
                return False, wait, False
            tok_sum = sum(int(t[1]) for t in slot["tokens"])
            if tok_sum + est_tokens > spec.tpm and slot["tokens"]:
                oldest = float(slot["tokens"][0][0])
                wait = max(1, int((oldest + 60.0) - now + 0.99))
                return False, wait, False
            return True, 0, False

    def build_candidates(
        self,
        preferred_model: str,
        available_models: Sequence[str],
        keys: Sequence[str],
        *,
        est_tokens: int = 250,
    ) -> list[QuotaCandidate]:
        """Order free ``(key, model)`` pairs, trying the preferred model first."""
        if not keys:
            return []
        ordered_models = [preferred_model] + [m for m in available_models if m != preferred_model]
        # Prefer secondary models with more daily quota remaining.
        primary_models = [ordered_models[0]]
        secondary = sorted(
            ordered_models[1:],
            key=lambda m: (
                self.model_summary(m, keys).rpd_limit - self.model_summary(m, keys).rpd_used
            ),
            reverse=True,
        )
        candidates: list[QuotaCandidate] = []
        for model in [*primary_models, *secondary]:
            for idx, key in enumerate(keys):
                ok, _wait, _day = self.slot_available(key, model, est_tokens=est_tokens)
                if ok:
                    candidates.append(QuotaCandidate(idx, key, model))
        return candidates

    def min_wait_seconds(self, models: Sequence[str], keys: Sequence[str]) -> tuple[int, bool]:
        """Return ``(min_wait_s, all_exhausted_day)`` when no candidate is free."""
        waits: list[int] = []
        any_not_daily = False
        for model in models:
            for key in keys:
                ok, wait, daily = self.slot_available(key, model)
                if ok:
                    return 0, False
                if not daily:
                    any_not_daily = True
                    if wait > 0:
                        waits.append(wait)
        if not any_not_daily:
            return 0, True
        return (min(waits) if waits else int(self._cooldown_s)), False

    def model_summary(self, model: str, keys: Sequence[str]) -> ModelUsageSummary:
        spec = quota_for(model)
        key_count = max(1, len(keys))
        with self._lock:
            now = self._clock()
            if not keys:
                return ModelUsageSummary(
                    model=model,
                    display_name=display_name_for(model),
                    rpm_used=0,
                    rpm_limit=spec.rpm,
                    rpd_used=0,
                    rpd_limit=spec.rpd,
                    wait_s=0,
                    exhausted_day=False,
                )
            rpm_used = 0
            rpd_used = 0
            waits: list[int] = []
            any_day_left = False
            any_free = False
            for key in keys:
                slot = self._slot(key, model, now)
                hits = len(slot["hits"])
                rpd = int(slot["rpd"])
                rpm_used += hits
                rpd_used += rpd
                daily = bool(slot["exhausted_day"]) or rpd >= spec.rpd
                if not daily:
                    any_day_left = True
                    if slot["cooldown_until"] > now:
                        waits.append(max(1, int(slot["cooldown_until"] - now + 0.99)))
                    elif hits >= spec.rpm and slot["hits"]:
                        waits.append(max(1, int((float(slot["hits"][0]) + 60.0) - now + 0.99)))
                    else:
                        any_free = True
            return ModelUsageSummary(
                model=model,
                display_name=display_name_for(model),
                rpm_used=rpm_used,
                rpm_limit=spec.rpm * key_count,
                rpd_used=rpd_used,
                rpd_limit=spec.rpd * key_count,
                wait_s=0 if (any_free or not any_day_left) else (min(waits) if waits else 0),
                exhausted_day=not any_day_left,
            )
