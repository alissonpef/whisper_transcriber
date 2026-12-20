"""LLM routing and privacy guard (RF-18, RF-19)."""

from __future__ import annotations

import logging
import threading
from typing import Any

import pytest

from tests.fakes import FakeLLM
from whisper_transcriber.llm.base import BackendUnavailable, LLMError, RateLimited
from whisper_transcriber.llm.privacy import find_secrets, has_secret
from whisper_transcriber.llm.prompts import ask_messages
from whisper_transcriber.llm.router import LLMRouter, RouterPolicy, StreamParameters

PRIVATE_KEY_TYPE = "OPENSSH PRIVATE KEY"
AWS_KEY = "AKIA" + "".join(chr(letter) for letter in range(ord("A"), ord("Q")))


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def make_router(
    *,
    mode: str = "auto",
    local: FakeLLM | None = None,
    cloud: FakeLLM | None = None,
    offline: bool = False,
    **kw: Any,
) -> LLMRouter:
    return LLMRouter(
        mode=mode,  # type: ignore[arg-type]
        local=local if local is not None else FakeLLM(["local"]),
        cloud=cloud if cloud is not None else FakeLLM(["cloud"], name="gemini", is_cloud=True),
        policy=RouterPolicy(offline=offline, **kw),
    )


def ask(router: LLMRouter, question: str = "what is a pod?", clipboard: str | None = None):
    answer = router.stream(
        ask_messages(question, clipboard),
        question=question,
        clipboard=clipboard,
        parameters=StreamParameters(300, 0.3, threading.Event()),
    )
    return answer, "".join(answer)


def test_offline_mode_never_uses_gemini() -> None:
    cloud = FakeLLM(["cloud"], name="gemini", is_cloud=True)
    for mode in ("auto", "gemini"):
        router = make_router(mode=mode, cloud=cloud, offline=True, cloud_clipboard="always")
        answer, text = ask(router)
        assert (answer.backend, text) == ("local", "local")
        assert answer.cloud_blocked == "offline"
    assert cloud.calls == []
    assert make_router(offline=True).cloud is None  # o router nem guarda o cliente


def test_auto_prefers_gemini_when_allowed() -> None:
    local = FakeLLM(["local"])
    router = make_router(local=local)
    answer, text = ask(router)
    assert (answer.backend, text, answer.cloud_blocked) == ("gemini", "cloud", None)
    assert local.calls == []

    # Without a cloud client (no key) or when unavailable: use local.
    assert (
        ask(make_router(cloud=FakeLLM(name="gemini", is_cloud=True, available=False)))[0].backend
        == "local"
    )
    no_key = LLMRouter(mode="auto", local=FakeLLM(["local"]), cloud=None)
    answer, _ = ask(no_key)
    assert (answer.backend, answer.cloud_blocked) == ("local", "no_client")
    # backend = "local" ignores the cloud even when available.
    assert ask(make_router(mode="local"))[0].backend == "local"


def test_gemini_429_falls_back_to_local() -> None:
    clock = Clock()
    cloud = FakeLLM(name="gemini", is_cloud=True, error=RateLimited("429"))
    local = FakeLLM(["local ", "answer"])
    router = make_router(cloud=cloud, local=local, cooldown_s=60, clock=clock)

    answer, text = ask(router)
    assert (answer.backend, text, answer.fell_back) == ("local", "local answer", True)
    assert len(cloud.calls) == 1  # No cloud retry within the same question.
    assert len(local.calls) == 1 and local.calls[0] == cloud.calls[0]  # Same question.

    # Cooldown: the next question does not even try the cloud.
    answer, _ = ask(router)
    assert (answer.backend, answer.cloud_blocked) == ("local", "cooldown")
    assert len(cloud.calls) == 1
    clock.now += 61
    cloud.error = None
    cloud.tokens = ["cloud"]
    assert ask(router)[0].backend == "gemini"


def test_clipboard_not_sent_to_cloud_by_default() -> None:
    cloud = FakeLLM(["cloud"], name="gemini", is_cloud=True)
    local = FakeLLM(["local"])
    router = make_router(cloud=cloud, local=local)  # Default cloud_clipboard = "never".
    assert router.cloud_clipboard == "never"

    answer, _ = ask(router, "what does this error mean?", "Traceback (most recent call last)")
    assert (answer.backend, answer.cloud_blocked) == ("local", "clipboard")  # A2.8
    assert cloud.calls == []
    assert "Traceback" in local.calls[0][1].content  # Local receives the context.

    # Without clipboard content, the same config uses the cloud.
    assert ask(router)[0].backend == "gemini"


def test_secret_detection_blocks_cloud(caplog: pytest.LogCaptureFixture) -> None:
    cloud = FakeLLM(["cloud"], name="gemini", is_cloud=True)
    router = make_router(cloud=cloud, cloud_clipboard="always")
    with caplog.at_level(logging.INFO, logger="whisper_transcriber"):
        answer, text = ask(router, "explain this error", f"aws_access_key_id = {AWS_KEY}")
    assert (answer.backend, text, answer.cloud_blocked) == ("local", "local", "secret")  # A2.9
    assert cloud.calls == []
    assert "cloud_blocked=secret" in caplog.text
    assert AWS_KEY not in caplog.text  # Logs report the secret type, never the value.

    # A secret in the question also blocks cloud; without secrets, "always" allows it.
    assert ask(router, f"my key is {AWS_KEY}, is it right?")[0].cloud_blocked == "secret"
    assert ask(router, "explain", "KeyError: 'x'")[0].backend == "gemini"
    # block_secrets = false is an explicit user choice.
    permissive = make_router(cloud_clipboard="always", block_secrets=False)
    assert ask(permissive, "explain", AWS_KEY)[0].backend == "gemini"


def test_confirm_mode_asks_only_when_clipboard_present() -> None:
    answers = iter([False, True])
    asked: list[bool] = []

    def confirm() -> bool:
        asked.append(True)
        return next(answers)

    router = make_router(cloud_clipboard="confirm", confirm=confirm)
    assert ask(router)[0].backend == "gemini" and asked == []  # No clipboard: do not prompt.
    assert ask(router, "explain", "log")[0].cloud_blocked == "not_confirmed"
    assert ask(router, "explain", "log")[0].backend == "gemini"
    assert len(asked) == 2
    # Without a confirmation callback (no UI), "confirm" behaves like "never".
    assert ask(make_router(cloud_clipboard="confirm"), "x", "log")[0].backend == "local"
    # Secrets block cloud before prompting the user.
    asked.clear()
    assert ask(router, "explain", AWS_KEY)[0].cloud_blocked == "secret" and asked == []


def test_explicit_gemini_mode_keeps_privacy_guard() -> None:
    cloud = FakeLLM(["cloud"], name="gemini", is_cloud=True)
    router = make_router(mode="gemini", cloud=cloud)
    assert ask(router)[0].backend == "gemini"
    assert ask(router, "explain", "context")[0].backend == "local"
    assert len(cloud.calls) == 1


def test_error_after_first_token_is_not_retried_locally() -> None:
    cloud = FakeLLM(
        ["part ", "two"],
        name="gemini",
        is_cloud=True,
        error=LLMError("connection dropped"),
        error_after=1,
    )
    local = FakeLLM(["local"])
    answer = make_router(cloud=cloud, local=local).stream(
        ask_messages("x"), question="x", parameters=StreamParameters(10, 0.3, threading.Event())
    )
    received: list[str] = []
    with pytest.raises(LLMError):
        received.extend(answer)  # repetir no local duplicaria a fala
    assert received == ["part "] and local.calls == []


def test_request_error_does_not_trigger_cooldown() -> None:
    class Http400(Exception):
        code = 400

    err = LLMError("400")
    err.__cause__ = Http400()
    router = make_router(cloud=FakeLLM(name="gemini", is_cloud=True, error=err))
    assert ask(router)[0].backend == "local"
    assert not router.cloud_cooling_down()
    router.cloud_failed(LLMError("timeout"))  # No HTTP cause: network/timeout.
    assert router.cloud_cooling_down()


def test_no_backend_available_raises_clear_error() -> None:
    router = LLMRouter(mode="auto", local=None, cloud=None)
    with pytest.raises(BackendUnavailable, match="`llm` extra"):
        ask(router)
    blocked = make_router(local=FakeLLM(available=False))
    with pytest.raises(BackendUnavailable, match="clipboard"):
        ask(blocked, "x", "context")


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        (f"-----BEGIN {PRIVATE_KEY_TYPE}-----\nb3Blbn", "private_key"),
        (AWS_KEY, "aws_access_key"),
        ("token ghp_" + "a1B2c3D4e5" * 4, "github_token"),
        ("github_pat_11ABCDEFG0123456789_abcdefghij", "github_pat"),
        ("OPENAI=sk-proj-abcdefghijklmnopqrstuvwx", "openai_key"),
        ("xoxb-1234567890-abcdefghij", "slack_token"),
        ("AIza" + "B" * 35, "google_api_key"),
        ("key: AIza" + "C" * 34 + "- end", "google_api_key"),
        (".".join(("eyJhbGciOiJIUzI1NiJ9", "eyJzdWIiOiIxMjM0In0", "c2lnbmF0dXJlX3h5eg")), "jwt"),
        ("DB_PASSWORD=hunter2!", "password_assignment"),
        ('"password": "mypassword123"', "password_assignment"),
        ("MY_API_KEY=" + "abcd" + "1234" + "efgh", "password_assignment"),
    ],
)
def test_secret_patterns(text: str, kind: str) -> None:
    assert kind in find_secrets(text)


@pytest.mark.parametrize(
    "text",
    [
        "the Kubernetes pod restarted due to out of memory",
        "use the command kubectl logs -f",
        "task-runner sk- has no key",
        "I forgot the wifi password",
        "Traceback (most recent call last): KeyError: 'token'",
        "",
    ],
)
def test_ordinary_text_is_not_a_secret(text: str) -> None:
    assert find_secrets(text) == []
    assert not has_secret(text, None)
