"""Anti-hallucination, aliases, and segment joining (RF-08, T1.7)."""

from __future__ import annotations

import pytest

from whisper_transcriber.config import SttSection
from whisper_transcriber.stt.base import SttRequest, Transcript
from whisper_transcriber.stt.glossary import Glossary, parse_hotwords
from whisper_transcriber.stt.postprocess import (
    PostProcessor,
    clean_spacing,
    is_blocklisted,
    is_prompt_echo,
    join_text,
)

STYLE = SttSection().style_prompt
HOTWORDS = "pytest, Kubernetes, PostgreSQL, Docker"


def transcript(text: str, *, no_speech: bool = False) -> Transcript:
    return Transcript(text, text, 1.0, 10, no_speech)


def processor() -> PostProcessor:
    glossary = Glossary(parse_hotwords("pytest => pai teste\nKubernetes => cubernetes"))
    return PostProcessor(SttSection().hallucination_blocklist, glossary, style_prompt=STYLE)


def test_drops_prompt_echo() -> None:
    req = SttRequest(hotwords=HOTWORDS, initial_prompt=f"{STYLE} roda o pytest")
    post = processor()
    # eco da frase de estilo (inteira ou em parte) e da lista de hotwords
    for echo in (
        STYLE,
        "Transcrição em português do Brasil.",
        "com pontuação correta",
        "pytest, Kubernetes, PostgreSQL.",
        "PYTEST KUBERNETES POSTGRESQL DOCKER",
        f"{STYLE} roda o pytest",
    ):
        assert post.process(transcript(echo), req, has_speech=True).dropped == "prompt_echo", echo
    # Not an echo: single term, new speech, and short tail repetition.
    for legit in ("pytest", "Kubernetes.", "roda o pytest de novo", "roda o pytest"):
        result = post.process(transcript(legit), req, has_speech=True)
        assert result.dropped is None and result.text, legit


def test_drops_blocklisted_hallucination() -> None:
    post = processor()
    req = SttRequest()
    for text in (
        "Obrigado por assistir.",
        "obrigado por assistir!",
        "Legendas pela comunidade Amara.org",
        "Inscreva-se no canal. Obrigado por assistir.",
    ):
        assert post.process(transcript(text), req, has_speech=True).dropped == "blocklist", text
    kept = post.process(transcript("Obrigado por assistir à reunião"), req, has_speech=True)
    assert kept.text == "Obrigado por assistir à reunião"


def test_drops_when_no_speech() -> None:
    post = processor()
    assert post.process(transcript("oi"), SttRequest(), has_speech=False).dropped == "no_vad_speech"
    assert (
        post.process(transcript("oi", no_speech=True), SttRequest(), has_speech=True).dropped
        == "no_speech"
    )
    assert post.process(transcript(" ... "), SttRequest(), has_speech=True).dropped == "empty"


def test_applies_aliases_and_spacing() -> None:
    result = processor().process(
        transcript("  roda o  pai teste no cubernetes . "), SttRequest(), has_speech=True
    )
    assert result.text == "roda o pytest no Kubernetes."


def test_helpers() -> None:
    assert clean_spacing("a  , b ;c !") == "a, b;c!"
    assert is_blocklisted("", ["x"]) is False
    assert is_prompt_echo("", equals=("x",)) is False


@pytest.mark.parametrize(
    ("previous", "new", "expected"),
    [
        ("", "roda o pytest.", "Roda o pytest."),
        ("Faz o merge.", "depois roda o pytest.", "Faz o merge. Depois roda o pytest."),
        ("Faz o merge e", "Roda o pytest.", "Faz o merge e roda o pytest."),
        ("Sobe o container", "Kubernetes agora.", "Sobe o container Kubernetes agora."),
        ("Sobe o container", "API nova.", "Sobe o container API nova."),
        ("Texto", "", "Texto"),
    ],
)
def test_join_text(previous: str, new: str, expected: str) -> None:
    assert join_text(previous, new, keep_case=["Kubernetes"]) == expected
