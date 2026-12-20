"""Sentence splitter for TTS (RF-20)."""

from __future__ import annotations

import pytest

from whisper_transcriber.tts.sentences import SentenceSplitter, clean_for_speech, split_sentences


def test_splits_on_sentence_boundaries_ptbr() -> None:
    text = (
        "O Sr. Silva falou com a Dra. Ana sobre o deploy. "
        "Use flags curtas, ex.: kubectl get pods -A. "
        "A latência caiu de 3.5 s para 1,2 s na versão v2.0.1! "
        "Funcionou? Sim… Acesse kubernetes.io para mais detalhes."
    )
    assert split_sentences(text) == [
        "O Sr. Silva falou com a Dra. Ana sobre o deploy.",
        "Use flags curtas, ex.: kubectl get pods -A.",
        "A latência caiu de 3.5 s para 1,2 s na versão v2.0.1!",
        "Funcionou?",
        "Sim…",
        "Acesse kubernetes.io para mais detalhes.",
    ]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Fale com J. Silva amanhã. Ok.", ["Fale com J. Silva amanhã.", "Ok."]),
        ("Escolha a opção A. Depois teste.", ["Escolha a opção A.", "Depois teste."]),
        ("Rode ls -R. Veja a saída.", ["Rode ls -R.", "Veja a saída."]),
        ("Isso vale p.ex. no Linux. Fim", ["Isso vale p.ex. no Linux.", "Fim"]),
        ("Discos, redes etc. e outros. Depois", ["Discos, redes etc. e outros.", "Depois"]),
        ("Tem bug, etc. Agora corrige.", ["Tem bug, etc.", "Agora corrige."]),
        ('Ele disse "pronto." Depois saiu.', ['Ele disse "pronto."', "Depois saiu."]),
        ("Espera... Pronto.", ["Espera...", "Pronto."]),
        ("Linha um\nLinha dois", ["Linha um", "Linha dois"]),
        ("Sem pontuação no fim", ["Sem pontuação no fim"]),
        ("", []),
    ],
)
def test_split_cases(text: str, expected: list[str]) -> None:
    assert split_sentences(text) == expected


def test_streaming_waits_for_lookahead() -> None:
    splitter = SentenceSplitter()
    assert splitter.feed("A versão é 3.") == []  # Could still be "3.5".
    assert splitter.feed("5 agora. ") == []  # Space without next letter: keep waiting.
    assert splitter.feed("Pronto") == ["A versão é 3.5 agora."]
    assert splitter.feed(". Fim.") == ["Pronto."]
    assert splitter.flush() == ["Fim."]
    assert splitter.pending == ""


def test_token_by_token_equals_whole_text() -> None:
    text = "Olá, Dr. Souza. O pod reiniciou 2.5 vezes? Não! Use kubectl logs -f."
    splitter = SentenceSplitter()
    streamed = [s for ch in text for s in splitter.feed(ch)] + splitter.flush()
    assert streamed == split_sentences(text)


def test_long_sentence_is_cut_at_soft_break() -> None:
    clause = "o serviço consulta o banco e devolve a resposta ao cliente"
    text = ", ".join([clause] * 8)  # ~470 chars with no period.
    parts = split_sentences(text)
    assert len(parts) >= 2
    assert all(len(p) <= 240 for p in parts)
    assert " ".join(parts).replace(" ,", ",") == text


def test_clean_for_speech_strips_markdown() -> None:
    assert clean_for_speech("**Use** o comando `kubectl logs`.") == "Use o comando kubectl logs."
    assert clean_for_speech("- Primeiro item") == "Primeiro item"
    assert clean_for_speech("## Título") == "Título"
    assert clean_for_speech("Veja [a doc](https://k8s.io).") == "Veja a doc."
    assert clean_for_speech("1. Passo um") == "Passo um"
    assert clean_for_speech("---") == ""
