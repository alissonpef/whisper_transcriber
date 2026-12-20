"""Model catalog displayed in the UI."""

from __future__ import annotations

from pathlib import Path

from whisper_transcriber.catalog import (
    CatalogSources,
    current_choice_id,
    gguf_cached,
    hf_cache_dir,
    llm_choices,
    stt_models,
)
from whisper_transcriber.config import Config


def _fake_cache(tmp_path: Path) -> Path:
    cache = tmp_path / "hub"
    (cache / "models--unsloth--Qwen3.5-4B-GGUF" / "snapshots" / "abc").mkdir(parents=True)
    (
        cache / "models--unsloth--Qwen3.5-4B-GGUF" / "snapshots" / "abc" / "Qwen3.5-4B-Q4_K_M.gguf"
    ).write_bytes(b"x")
    (cache / "models--other--Model-GGUF" / "snapshots" / "d").mkdir(parents=True)
    (cache / "models--other--Model-GGUF" / "snapshots" / "d" / "m-q4.gguf").write_bytes(b"x")
    (cache / "models--Systran--faster-whisper-small").mkdir()
    return cache


def test_stt_models_marks_cached(tmp_path: Path) -> None:
    models = {m.name: m for m in stt_models(_fake_cache(tmp_path))}
    assert models["small"].cached and not models["medium"].cached
    assert list(models)[:4] == ["tiny", "base", "small", "medium"]


def test_llm_choices_local_gemini_and_cache(tmp_path: Path) -> None:
    cache = _fake_cache(tmp_path)
    choices = llm_choices(Config(), CatalogSources(True, False, cloud_reason="no key", cache=cache))
    by_id = {c.id: c for c in choices}
    assert by_id["local:unsloth/Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_K_M.gguf"].cached
    assert not by_id["local:unsloth/Qwen3.5-2B-GGUF/Qwen3.5-2B-Q4_K_M.gguf"].cached
    assert "local:other/Model-GGUF/m-q4.gguf" not in by_id  # Fixed list, unpolluted by cache.
    gem = by_id["gemini:gemini-3.5-flash-lite"]
    assert not gem.available and gem.reason == "no key" and "Google" in gem.description


def test_unavailable_without_llama(tmp_path: Path) -> None:
    choices = llm_choices(Config(), CatalogSources(False, True, cache=tmp_path / "empty"))
    locals_ = [c for c in choices if c.kind == "local"]
    assert locals_ and all(not c.available and "llm" in c.reason for c in locals_)
    assert all(c.available for c in choices if c.kind == "gemini")


def test_current_choice_id() -> None:
    cfg = Config()
    assert current_choice_id(cfg).startswith("local:unsloth/Qwen3.5-2B")
    cfg.rewrite.backend = "gemini"
    assert current_choice_id(cfg) == "gemini:gemini-3.5-flash-lite"


def test_hf_cache_dir_env(tmp_path: Path) -> None:
    assert hf_cache_dir({"HF_HUB_CACHE": str(tmp_path)}) == tmp_path
    assert hf_cache_dir({"HF_HOME": str(tmp_path)}) == tmp_path / "hub"
    assert not gguf_cached(tmp_path, "a/b", "c.gguf")
