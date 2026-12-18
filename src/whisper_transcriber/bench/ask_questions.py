"""Technical questions in PT-BR for comparing LLMs (rule 6.4-4) and measuring latency (A2.5).

Each question has groups of required words in the answer: it scores (1 point) if it mentions
**at least one term from each group** (accent-insensitive, case-insensitive). This is an
automatic, reproducible proxy for "correct answer"; it does not measure fluency or spoken style,
which are left for the subjective evaluation recorded in ``SUMMARY.md``. The questions are
synthetic (no personal data).
"""

from __future__ import annotations

from dataclasses import dataclass

from whisper_transcriber.stt.glossary import fold


@dataclass(frozen=True, slots=True)
class AskQuestion:
    id: str
    text: str
    must: tuple[tuple[str, ...], ...]  # At least one term from each group must appear.


QUESTIONS: tuple[AskQuestion, ...] = (
    AskQuestion("q01", "O que é um pod no Kubernetes?", (("contêiner", "container"),)),
    AskQuestion(
        "q02",
        "Para que serve o comando git rebase?",
        (("histórico", "commits"), ("reaplic", "reescrev", "linear", "base", "mover", "reorganiz")),
    ),
    AskQuestion(
        "q03",
        "O que faz o comando kubectl get pods?",
        (("lista", "mostra", "exibe", "retorna"), ("pods",)),
    ),
    AskQuestion(
        "q04",
        "Qual a diferença entre uma lista e uma tupla em Python?",
        (("mutáve", "modific", "alter"), ("imutáve", "não pode", "não muda", "não é possível")),
    ),
    AskQuestion(
        "q05", "O que significa o código de status HTTP 404?", (("não encontrad", "not found"),)
    ),
    AskQuestion(
        "q06",
        "O que é uma chave primária em um banco de dados?",
        (("identific", "única", "exclusiv"), ("linha", "registro", "tabela")),
    ),
    AskQuestion("q07", "Para que serve o comando chmod no Linux?", (("permiss",),)),
    AskQuestion(
        "q08",
        "O que é um container Docker?",
        (("isolad", "processo", "empacot", "ambiente"), ("aplica",)),
    ),
    AskQuestion(
        "q09",
        "O que faz o comando git pull?",
        (
            ("busca", "baixa", "atualiza", "traz", "obtém", "fetch"),
            ("merge", "mescla", "integra", "remot", "repositório"),
        ),
    ),
    AskQuestion(
        "q10",
        "O que é uma variável de ambiente?",
        (("valor", "configur", "nome"), ("sistema", "processo", "programa", "ambiente")),
    ),
    AskQuestion(
        "q11",
        "Para que serve o comando grep?",
        (("busca", "procura", "pesquis", "filtra", "padr"), ("texto", "arquivo", "linha")),
    ),
    AskQuestion(
        "q12",
        "O que é uma API REST?",
        (
            ("http", "requisi", "recurso"),
            ("interface", "comunica", "serviço", "aplica"),
        ),
    ),
    AskQuestion(
        "q13",
        "O que significa a sigla CPU?",
        (("unidade central de processamento", "central processing unit", "processador"),),
    ),
    AskQuestion(
        "q14",
        "Para que serve um índice em um banco de dados?",
        (("rápid", "desempenho", "velocidade", "performance", "acelera", "consulta", "busca"),),
    ),
    AskQuestion(
        "q15",
        "O que é o pip em Python?",
        (("gerenciador", "instala", "pacote"), ("python", "bibliotec", "pacote")),
    ),
    AskQuestion("q16", "Como listo os arquivos de uma pasta no Linux?", (("ls",),)),
    AskQuestion(
        "q17",
        "O que é um commit no Git?",
        (
            ("salva", "registro", "snapshot", "ponto", "alteraç", "mudanç", "versão", "grava"),
            ("histórico", "repositório", "git"),
        ),
    ),
    AskQuestion(
        "q18",
        "O que é SSH?",
        (("segur", "criptograf", "remot"), ("protocolo", "conexão", "acesso", "shell", "terminal")),
    ),
    AskQuestion(
        "q19",
        "O que o comando docker ps mostra?",
        (("contêiner", "container"), ("execu", "rodando", "ativ", "lista")),
    ),
    AskQuestion("q20", "Qual a complexidade de uma busca binária?", (("log",),)),
)


def score_answer(question: AskQuestion, answer: str) -> bool:
    folded = fold(answer)
    return all(any(fold(term) in folded for term in group) for group in question.must)
