"""History: search latency across N synthetic entries (A2.7, RNF-15).

Generates ``--rows`` synthetic entries (PT-BR technical phrases combined with a fixed seed) in a
temporary SQLite database, measures ``search`` with varied queries (single word, prefix, two
words, accented and unaccented, no results) and prints p50/p95. No real user data.

Example::

    uv run python -m whisper_transcriber.bench.run_history --rows 50000
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from whisper_transcriber.bench.metrics import percentile
from whisper_transcriber.bench.results import (
    RESULTS_DIR,
    append_csv,
    run_metadata,
    safe_console,
)
from whisper_transcriber.history.store import HistoryEntry, SQLiteHistoryStore

WORDS = [
    "kubernetes",
    "pod",
    "container",
    "cluster",
    "deploy",
    "pipeline",
    "commit",
    "branch",
    "merge",
    "rebase",
    "docker",
    "imagem",
    "volume",
    "rede",
    "serviço",
    "balanceador",
    "latência",
    "transcrição",
    "áudio",
    "modelo",
    "whisper",
    "token",
    "prompt",
    "função",
    "classe",
    "módulo",
    "teste",
    "cobertura",
    "relatório",
    "configuração",
    "variável",
    "ambiente",
    "produção",
    "homologação",
    "banco",
    "consulta",
    "índice",
    "migração",
    "servidor",
    "requisição",
    "resposta",
    "erro",
    "exceção",
    "memória",
    "processador",
    "placa",
    "vídeo",
    "fila",
    "mensagem",
    "evento",
    "assinatura",
    "certificado",
    "chave",
    "senha",
]
QUERIES = (
    "kubernetes",
    "contêiner",  # com acento (o texto tem 'container')
    "transcri",  # prefixo
    "latencia",  # sem acento (o texto tem 'latência')
    "pod deploy",
    "migração banco",
    "certificado chave senha",
    "inexistentexyz",
)
FIELDS = (
    "git_sha",
    "date",
    "os",
    "os_version",
    "arch",
    "accel",
    "hardware_id",
    "config_hash",
    "mode",
    "rows",
    "queries",
    "p50_ms",
    "p95_ms",
    "max_ms",
    "target_p95_ms",
    "passed",
)


def synthetic(rng: np.random.Generator, index: int, base: datetime) -> HistoryEntry:
    words = rng.choice(WORDS, size=int(rng.integers(6, 31)))
    text = " ".join(words).capitalize() + "."
    return HistoryEntry(
        id=None,
        created_at=(base + timedelta(seconds=index * 37)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        kind="question" if index % 5 == 0 else "dictation",
        text=text,
        answer="Synthetic answer." if index % 5 == 0 else None,
        stt_model="small",
        device="cpu",
        audio_secs=round(float(rng.uniform(1.0, 30.0)), 1),
    )


def main(argv: list[str] | None = None) -> int:
    safe_console()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--repeats", type=int, default=20, help="repeats per query")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--no-fts", action="store_true", help="force LIKE mode (fallback)")
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "history_search.csv")
    args = parser.parse_args(argv)

    if min(args.rows, args.repeats, args.limit) <= 0:
        parser.error("--rows, --repeats and --limit must be positive")
    rng = np.random.default_rng(args.seed)
    base = datetime(2025, 1, 1, tzinfo=UTC)
    with tempfile.TemporaryDirectory() as tmp:
        store = SQLiteHistoryStore(Path(tmp) / "history.db", use_fts=False if args.no_fts else None)
        started = time.perf_counter()
        for index in range(args.rows):
            store.add(synthetic(rng, index, base))
        sys.stdout.write(
            str(f"{store.count()} rows in {time.perf_counter() - started:.1f} s ({store.mode})")
            + "\n"
        )

        for query in QUERIES:  # aquecimento
            store.search(query, limit=args.limit)
        samples: list[float] = []
        for _ in range(args.repeats):
            for query in QUERIES:
                started = time.perf_counter()
                store.search(query, limit=args.limit)
                samples.append((time.perf_counter() - started) * 1000)
        store.close()

    p50, p95 = percentile(samples, 50), percentile(samples, 95)
    target = 50.0
    row = {
        **run_metadata(
            "cpu", {"rows": args.rows, "seed": args.seed, "mode": "like" if args.no_fts else "fts5"}
        ),
        "mode": "like" if args.no_fts else "fts5",
        "rows": args.rows,
        "queries": len(samples),
        "p50_ms": round(p50, 2),
        "p95_ms": round(p95, 2),
        "max_ms": round(max(samples), 2),
        "target_p95_ms": target,
        "passed": p95 <= target,
    }
    append_csv(args.out, [row], FIELDS)
    sys.stdout.write(
        str(
            f"search p50={p50:.2f} ms p95={p95:.2f} ms"
            f" max={max(samples):.2f} ms"
            f" (target p95 <= {target:.0f} ms) -> {('OK' if p95 <= target else 'FAILED')}"
        )
        + "\n"
    )
    return 0 if p95 <= target else 1


if __name__ == "__main__":
    raise SystemExit(main())
