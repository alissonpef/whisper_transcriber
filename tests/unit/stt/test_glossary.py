"""hotwords.txt glossary: parser, aliases, and token budget (RF-14)."""

from __future__ import annotations

import os
from pathlib import Path

from tests.fakes import FakeHfTokenizer
from whisper_transcriber.config import REPO_ROOT
from whisper_transcriber.stt.glossary import (
    MAX_LINES,
    Glossary,
    GlossaryEntry,
    GlossaryWatcher,
    build_hotwords,
    check_glossary,
    fold,
    load_glossary,
    parse_hotwords,
)

SAMPLE = """\
# hotwords.txt — comentário
pytest => pai teste | pai test | pytaste
Kubernetes => cubernetes | kubernets | cuber netes

PostgreSQL => postgres q l | póstgres
llama.cpp => lhama cpp | llama cpp | lama cpp
uv
GitHub Actions => github action | git hub actions
   commit
pytest => duplicado
"""


def count_tokens(text: str) -> int:
    return len(FakeHfTokenizer().encode(text, add_special_tokens=False).ids)


def test_parse_hotwords_file(tmp_path: Path) -> None:
    path = tmp_path / "hotwords.txt"
    path.write_text(SAMPLE, encoding="utf-8")
    glossary = load_glossary(path)
    assert glossary.terms == [
        "pytest",
        "Kubernetes",
        "PostgreSQL",
        "llama.cpp",
        "uv",
        "GitHub Actions",
        "commit",
    ]
    assert glossary.entries[0] == GlossaryEntry("pytest", ("pai teste", "pai test", "pytaste"))
    assert glossary.entries[4] == GlossaryEntry("uv", ())
    assert glossary.source == path


def test_parse_ignores_empty_variants_and_caps_lines() -> None:
    assert parse_hotwords("Ruff =>  | ruf |  ") == [GlossaryEntry("Ruff", ("ruf",))]
    assert parse_hotwords("=> no term") == []
    many = "\n".join(f"term{i}" for i in range(MAX_LINES + 20))
    assert len(parse_hotwords(many)) == MAX_LINES


def test_missing_file_is_empty_glossary(tmp_path: Path) -> None:
    assert load_glossary(tmp_path / "does-not-exist.txt").entries == []
    assert load_glossary(None).apply_aliases("text") == "text"


def test_bundled_example_parses() -> None:
    glossary = load_glossary(REPO_ROOT / "configs" / "hotwords.example.txt")
    assert len(glossary.entries) >= 50
    assert "pytest" in glossary.terms and "Kubernetes" in glossary.terms


def test_alias_replacement_word_boundary() -> None:
    glossary = Glossary(parse_hotwords(SAMPLE))
    assert glossary.apply_aliases("roda o pai teste no cubernetes") == (
        "roda o pytest no Kubernetes"
    )
    # case- e acento-insensível; espaços múltiplos entre as palavras do alias
    assert glossary.apply_aliases("Pai  Teste e POSTGRES Q L") == "pytest e PostgreSQL"
    # acento-insensível: "póstgres" também casa com "postgres"
    assert glossary.apply_aliases("migra para o Postgres, ok") == "migra para o PostgreSQL, ok"
    assert glossary.apply_aliases("migra para o postgresql") == "migra para o postgresql"
    assert glossary.apply_aliases("sobe o póstgres.") == "sobe o PostgreSQL."
    # fronteira de palavra: não troca dentro de outra palavra
    assert glossary.apply_aliases("pai testemunha") == "pai testemunha"
    assert glossary.apply_aliases("kubernetsx") == "kubernetsx"
    # o alias mais longo vence ("lama cpp" não deixa "cpp" solto)
    assert glossary.apply_aliases("compila o lama cpp agora") == "compila o llama.cpp agora"
    # pontuação ao redor é preservada
    assert glossary.apply_aliases("(git hub actions)!") == "(GitHub Actions)!"


def test_fold_keeps_length() -> None:
    for text in ("Ação çÃo", "İstanbul", "naïve façade", "pytest"):
        assert len(fold(text)) == len(text)
    assert fold("Póstgres AÇÃO") == "postgres acao"


def test_token_budget_truncation() -> None:
    entries = parse_hotwords(SAMPLE)
    full = build_hotwords(entries, 200, count_tokens)
    assert full.excluded == ()
    assert full.hotwords == "pytest, Kubernetes, PostgreSQL, llama.cpp, uv, GitHub Actions, commit"

    budget = build_hotwords(entries, 6, count_tokens)
    # "pytest , Kubernetes , PostgreSQL" = 5 tokens; com ", llama.cpp" = 7 > 6
    assert budget.included == ("pytest", "Kubernetes", "PostgreSQL")
    assert budget.hotwords == "pytest, Kubernetes, PostgreSQL"
    assert budget.tokens <= 6
    assert budget.excluded == ("llama.cpp", "uv", "GitHub Actions", "commit")

    none = build_hotwords(entries, 0, count_tokens)
    assert none.hotwords is None and len(none.excluded) == len(entries)


def test_aliases_apply_even_outside_budget() -> None:
    glossary = Glossary(parse_hotwords(SAMPLE))
    assert glossary.budget(1, count_tokens).included == ("pytest",)
    assert glossary.apply_aliases("git hub actions") == "GitHub Actions"


def test_reload_on_mtime_change(tmp_path: Path) -> None:

    path = tmp_path / "hotwords.txt"
    path.write_text("pytest => pai teste\n", encoding="utf-8")
    watcher = GlossaryWatcher(path)
    assert watcher.refresh() is True  # 1ª carga
    assert watcher.glossary.terms == ["pytest"]
    assert watcher.refresh() is False  # nada mudou: não relê

    path.write_text("pytest => pai teste\nKubernetes => cubernetes\n", encoding="utf-8")
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 2_000_000_000))  # mtime avança
    assert watcher.refresh() is True
    assert watcher.glossary.terms == ["pytest", "Kubernetes"]
    assert watcher.glossary.apply_aliases("o cubernetes caiu") == "o Kubernetes caiu"

    path.unlink()  # arquivo removido: glossário vazio, sem erro
    assert watcher.refresh() is True
    assert watcher.glossary.terms == []
    assert watcher.refresh() is False


def test_unreadable_glossary_keeps_previous(tmp_path: Path) -> None:

    path = tmp_path / "hotwords.txt"
    path.write_text("pytest\n", encoding="utf-8")
    watcher = GlossaryWatcher(path)
    watcher.refresh()
    path.write_bytes(b"\xff\xfe\xfa broken latin-1 term \xe9\n")
    assert watcher.refresh() is False
    assert watcher.glossary.terms == ["pytest"]


def test_check_glossary_report(tmp_path: Path) -> None:

    path = tmp_path / "hotwords.txt"
    path.write_text(SAMPLE, encoding="utf-8")
    report = check_glossary(path, 5, count_tokens)
    assert report["terms"] == 7
    assert report["aliases"] == 13  # 3 + 3 + 2 + 3 + 2
    assert report["included"] == ["pytest", "Kubernetes", "PostgreSQL"]
    assert report["tokens"] == 5  # "pytest, Kubernetes, PostgreSQL" = 3 palavras + 2 vírgulas
    assert report["excluded"] == ["llama.cpp", "uv", "GitHub Actions", "commit"]
    warnings = report["warnings"]
    assert any("duplicate term" in w and "pytest" in w for w in warnings)
    assert any("4 term(s) outside the 5-token budget" in w for w in warnings)
