"""Gemini backend with mocked SDK (CI runs without the ``cloud`` extra)."""

from __future__ import annotations

import sys
import threading
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import pytest

from whisper_transcriber.config import Config, LlmGemini
from whisper_transcriber.llm.base import BackendUnavailable, ChatMessage, LLMError, RateLimited
from whisper_transcriber.llm.gemini import GeminiClient, api_key_from_env, build_gemini, to_gemini


class FakeAPIError(Exception):
    def __init__(self, code: int, status: str | None = None) -> None:
        super().__init__(f"{code} {status}")
        self.code = code
        self.status = status


class Recorder(dict[str, Any]):
    """Replaces ``types.X(**kwargs)`` while recording arguments."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(kwargs)


class FakeModels:
    def __init__(self, script: dict[str, list[Any]]) -> None:
        self.script = script  # model -> chunks (str) or mid-stream exception.
        self.calls: list[dict[str, Any]] = []
        self.closed = 0

    def generate_content_stream(self, *, model: str, contents: Any, config: Any) -> Iterator[Any]:
        self.calls.append({"model": model, "contents": contents, "config": config})
        items = self.script[model]

        def gen() -> Iterator[Any]:
            try:
                for item in items:
                    if isinstance(item, Exception):
                        raise item
                    yield SimpleNamespace(text=item)
            finally:
                self.closed += 1

        return gen()


class FakeGenai:
    def __init__(self, script: dict[str, list[Any]]) -> None:
        self.models = FakeModels(script)
        self.clients: list[dict[str, Any]] = []
        outer = self

        class Client:
            def __init__(self, **kwargs: Any) -> None:
                outer.clients.append(kwargs)
                self.models = outer.models

        self.module = SimpleNamespace(Client=Client)
        self.types = SimpleNamespace(
            HttpOptions=Recorder,
            HttpRetryOptions=Recorder,
            GenerateContentConfig=Recorder,
        )
        self.errors = SimpleNamespace(APIError=FakeAPIError)

    def loader(self) -> tuple[Any, Any, Any]:
        return self.module, self.types, self.errors


MESSAGES = [ChatMessage("system", "be brief"), ChatMessage("user", "what is a pod?")]


def make_client(script: dict[str, list[Any]], **cfg: Any) -> tuple[GeminiClient, FakeGenai]:
    fake = FakeGenai(script)
    client = GeminiClient(LlmGemini(**cfg), api_keys=["fake-key"], genai_loader=fake.loader)
    return client, fake


def collect(client: GeminiClient, cancel: threading.Event | None = None) -> str:
    stream = client.stream(
        MESSAGES, max_tokens=300, temperature=0.3, cancel=cancel or threading.Event()
    )
    return "".join(stream)


def test_stream_maps_chunks_to_text() -> None:
    client, fake = make_client(
        {"gemini-3.5-flash-lite": ["A pod ", None, "", "is the smallest unit."]}
    )
    assert collect(client) == "A pod is the smallest unit."

    call = fake.models.calls[0]
    assert call["model"] == "gemini-3.5-flash-lite"
    assert call["contents"] == [{"role": "user", "parts": [{"text": "what is a pod?"}]}]
    assert call["config"] == {
        "system_instruction": "be brief",
        "max_output_tokens": 300,
        "temperature": 0.3,
    }
    # Timeout in ms and no automatic SDK retries (rule 5: the router decides).
    options = fake.clients[0]["http_options"]
    assert options["timeout"] == 20_000 and options["retry_options"] == {"attempts": 1}
    assert fake.clients[0]["api_key"] == "fake-key"
    assert fake.models.closed == 1


def test_resource_exhausted_raises_rate_limited() -> None:
    for exc in (FakeAPIError(429, "RESOURCE_EXHAUSTED"), FakeAPIError(0, "RESOURCE_EXHAUSTED")):
        client, fake = make_client({"gemini-3.5-flash-lite": [exc]})
        with pytest.raises(RateLimited):
            collect(client)
        assert len(fake.models.calls) == 1  # Does not try fallback_model on the same quota.


def test_missing_model_uses_fallback_once() -> None:
    script = {
        "gemini-3.5-flash-lite": [FakeAPIError(404, "NOT_FOUND")],
        "gemini-3.1-flash-lite": ["ok"],
    }
    client, fake = make_client(script)
    assert collect(client) == "ok"
    assert [c["model"] for c in fake.models.calls] == list(script)


def test_other_errors_become_llm_error() -> None:
    client, _ = make_client({"gemini-3.5-flash-lite": [FakeAPIError(500, "INTERNAL")]})
    with pytest.raises(LLMError, match="500") as info:
        collect(client)
    assert not isinstance(info.value, RateLimited)

    client, _ = make_client({"gemini-3.5-flash-lite": ["a", TimeoutError("slow")]})
    with pytest.raises(LLMError, match="TimeoutError"):
        collect(client)


def test_cancel_stops_stream() -> None:
    cancel = threading.Event()
    client, fake = make_client({"gemini-3.5-flash-lite": ["one ", "two ", "three"]})
    stream = client.stream(MESSAGES, max_tokens=10, temperature=0.3, cancel=cancel)
    assert next(stream) == "one "
    cancel.set()
    assert list(stream) == []
    assert fake.models.closed == 1


def test_build_gemini_requires_key_and_online(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = Config()
    assert build_gemini(cfg, env={}) is None
    assert build_gemini(cfg, env={"GEMINI_API_KEY": "  "}) is None
    assert isinstance(build_gemini(cfg, env={"GOOGLE_API_KEY": "k"}), GeminiClient)
    assert api_key_from_env(cfg.llm.gemini, {"GEMINI_API_KEY": "a", "GOOGLE_API_KEY": "b"}) == "a"

    cfg.llm.gemini.enabled = False
    assert build_gemini(cfg, env={"GEMINI_API_KEY": "k"}) is None
    cfg.llm.gemini.enabled = True
    cfg.privacy.offline = True
    monkeypatch.delitem(sys.modules, "google.genai", raising=False)
    assert build_gemini(cfg, env={"GEMINI_API_KEY": "k"}) is None
    assert "google.genai" not in sys.modules  # offline nem importa o SDK
    with pytest.raises(BackendUnavailable):
        GeminiClient(cfg.llm.gemini, api_keys=["k"], offline=True)


def test_missing_sdk_is_backend_unavailable() -> None:
    def broken() -> tuple[Any, Any, Any]:
        raise BackendUnavailable("google-genai not installed")

    client = GeminiClient(LlmGemini(), api_keys=["k"], genai_loader=broken)
    with pytest.raises(BackendUnavailable, match="not installed"):
        collect(client)


def test_to_gemini_roles() -> None:
    system, contents = to_gemini(
        [ChatMessage("system", "s"), ChatMessage("user", "u"), ChatMessage("assistant", "a")]
    )
    assert system == "s"
    assert [c["role"] for c in contents] == ["user", "model"]
    assert to_gemini([ChatMessage("user", "u")])[0] is None
