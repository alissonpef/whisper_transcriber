"""Tests for Gemini quota tracker and automatic key/model rotation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tests.unit.llm.test_gemini import FakeAPIError, FakeGenai
from whisper_transcriber.config import LlmGemini
from whisper_transcriber.llm.base import ChatMessage, RateLimited
from whisper_transcriber.llm.gemini import GeminiClient, GeminiServices
from whisper_transcriber.llm.quota import (
    GeminiQuotaTracker,
    api_keys_from_env,
    is_allowed_gemini_model,
)


def test_allowed_gemini_models_only_requested_families() -> None:
    for ok in (
        "gemini-4-hydrogen",
        "gemini-3.8-flash",
        "gemini-3.6-flash",
        "gemini-3-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-2.5-flash-lite",
        "gemma-4-31b-it",
        "gemma-4-26b-a4b-it",
    ):
        assert is_allowed_gemini_model(ok), ok

    for blocked in (
        "gemini-4-neon",
        "gemini-4-carbon",
        "gemini-4-argon",
        "gemini-3.1-pro",
        "gemini-3.8-flash-tts",
        "gemini-3.1-flash-image",
        "gemini-3-flash-live",
        "gemini-2-flash",
        "gemini-2-flash-lite",
        "gemini-embedding-001",
    ):
        assert not is_allowed_gemini_model(blocked), blocked


def test_api_keys_from_env_collects_and_dedupes() -> None:
    env = {
        "GEMINI_API_KEY": "k1",
        "GEMINI_API_KEYS": "k2, k1; k3",
        "GEMINI_API_KEY_1": "k3",
        "GEMINI_API_KEY_2": "k4",
        "GOOGLE_API_KEY": "k5",
    }
    assert api_keys_from_env("GEMINI_API_KEY", env) == ["k1", "k2", "k3", "k4", "k5"]


def test_quota_tracker_rotates_on_rpm_and_persists(tmp_path: Path) -> None:
    now = [1_700_000_000.0]
    state = tmp_path / "gemini_quota.json"
    tracker = GeminiQuotaTracker(state, clock=lambda: now[0])
    keys = ["key-a", "key-b"]
    pool = ["gemini-4-hydrogen", "gemini-3.5-flash-lite"]

    # gemini-4-hydrogen tem 5 RPM por chave
    for _ in range(5):
        tracker.record_request("key-a", "gemini-4-hydrogen")
    cands = tracker.build_candidates("gemini-4-hydrogen", pool, keys)
    # key-a is exhausted this minute for hydrogen, so try key-b first.
    assert (cands[0].key, cands[0].model) == ("key-b", "gemini-4-hydrogen")

    # Recarrega do disco: contagem persiste
    reloaded = GeminiQuotaTracker(state, clock=lambda: now[0])
    summary = reloaded.model_summary("gemini-4-hydrogen", keys)
    assert summary.rpd_used == 5 and summary.rpd_limit == 40

    # Advance 61s -> key-a RPM is available again.
    now[0] += 61.0
    cands_after = reloaded.build_candidates("gemini-4-hydrogen", pool, keys)
    assert (cands_after[0].key, cands_after[0].model) == ("key-a", "gemini-4-hydrogen")


def test_gemini_client_rotates_keys_and_models_on_429(tmp_path: Path) -> None:
    now = [1_700_000_000.0]
    tracker = GeminiQuotaTracker(tmp_path / "q.json", clock=lambda: now[0])
    events: list[tuple[str, str]] = []
    fake = FakeGenai(
        {
            "gemini-4-hydrogen": [FakeAPIError(429, "RESOURCE_EXHAUSTED")],
            "gemini-3.5-flash-lite": ["ok from queue"],
        }
    )
    client = GeminiClient(
        LlmGemini(model="gemini-4-hydrogen"),
        api_keys=["key-1"],
        genai_loader=fake.loader,
        services=GeminiServices(
            tracker=tracker,
            models_provider=lambda: ["gemini-4-hydrogen", "gemini-3.5-flash-lite"],
            on_event=lambda k, m: events.append((k, m)),
        ),
    )
    out = "".join(
        client.stream(
            [ChatMessage("system", "s"), ChatMessage("user", "u")],
            max_tokens=100,
            temperature=0.2,
            cancel=__import__("threading").Event(),
        )
    )
    assert out == "ok from queue"
    assert [c["model"] for c in fake.models.calls] == [
        "gemini-4-hydrogen",
        "gemini-3.5-flash-lite",
    ]
    assert events and events[0][0] == "rotated"


def test_gemini_client_notifies_when_all_quotas_exhausted(tmp_path: Path) -> None:
    now = [1_700_000_000.0]
    tracker = GeminiQuotaTracker(tmp_path / "q.json", clock=lambda: now[0])
    events: list[tuple[str, str]] = []
    fake = FakeGenai({"gemini-4-hydrogen": [FakeAPIError(429, "RESOURCE_EXHAUSTED")]})
    client = GeminiClient(
        LlmGemini(model="gemini-4-hydrogen", fallback_model=""),
        api_keys=["key-1"],
        genai_loader=fake.loader,
        services=GeminiServices(
            tracker=tracker,
            models_provider=lambda: ["gemini-4-hydrogen"],
            on_event=lambda k, m: events.append((k, m)),
        ),
    )
    with pytest.raises(RateLimited, match="Gemini"):
        list(
            client.stream(
                [ChatMessage("user", "hi")],
                max_tokens=50,
                temperature=0.2,
                cancel=__import__("threading").Event(),
            )
        )
    assert events and events[-1][0] == "exhausted"


def test_gemma_folds_system_instruction_into_user_message(tmp_path: Path) -> None:
    fake = FakeGenai({"gemma-4-31b-it": ["gemma answer"]})
    tracker = GeminiQuotaTracker(tmp_path / "q.json")
    client = GeminiClient(
        LlmGemini(model="gemma-4-31b-it"),
        api_keys=["key-1"],
        genai_loader=fake.loader,
        services=GeminiServices(
            tracker=tracker,
            models_provider=lambda: ["gemma-4-31b-it"],
        ),
    )
    out = "".join(
        client.stream(
            [ChatMessage("system", "be direct"), ChatMessage("user", "hi")],
            max_tokens=50,
            temperature=0.2,
            cancel=__import__("threading").Event(),
        )
    )
    assert out == "gemma answer"
    call: dict[str, Any] = fake.models.calls[0]
    assert call["config"]["system_instruction"] is None
    assert "be direct" in call["contents"][0]["parts"][0]["text"]
