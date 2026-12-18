"""Model catalog selectable in the UI (STT, local LLM, and Gemini).

Data and cheap checks only (nothing is loaded or downloaded here). Local models cover
the Qwen family up to 7B in GGUF; cloud models cover only the Hydrogen, Gemini Flash,
Gemini Flash Lite, and Gemma families defined in ``docs/gemini.md``.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from whisper_transcriber.config import Config
from whisper_transcriber.llm.quota import (
    GEMINI_QUOTAS,
    display_name_for,
    is_allowed_gemini_model,
    quota_for,
)


@dataclass(frozen=True, slots=True)
class SttModel:
    name: str
    description: str
    cached: bool = False


@dataclass(frozen=True, slots=True)
class LlmChoice:
    """A rewrite/ask model choice. ``kind`` = ``local`` (GGUF) or ``gemini`` (cloud)."""

    id: str
    kind: str
    label: str
    description: str
    repo_id: str = ""
    filename: str = ""
    model_path: str = ""
    gemini_model: str = ""
    available: bool = True
    reason: str = ""  # Empty when available.
    cached: bool = False


STT_MODELS: tuple[tuple[str, str], ...] = (
    ("tiny", "Lightest (~75 MB); maximum speed, lower accuracy on technical terms"),
    ("base", "Light (~150 MB); fast for simple everyday notes"),
    ("small", "Default (~500 MB); great balance between speed and accuracy in PT-BR"),
    ("medium", "High accuracy (~1.5 GB); recommended for GPU or dense technical text"),
    ("large-v3", "Maximum accuracy (~3 GB); requires a GPU with plenty of memory"),
    ("large-v3-turbo", "Near large-v3 accuracy at half the cost; requires GPU"),
    ("distil-large-v3", "Fast distilled version (~1.5 GB); stronger focus on English"),
)

# Qwen models up to 4B in a single GGUF file.
LOCAL_LLMS: tuple[tuple[str, str, str, str, str], ...] = (
    (
        "Qwen3.5 2B (default)",
        "unsloth/Qwen3.5-2B-GGUF",
        "Qwen3.5-2B-Q4_K_M.gguf",
        "~1.3 GB · Recent hybrid architecture; great balance between speed and accuracy",
        "",
    ),
    (
        "Qwen3.5 4B",
        "unsloth/Qwen3.5-4B-GGUF",
        "Qwen3.5-4B-Q4_K_M.gguf",
        "~2.7 GB · 3.5 generation up to 4B; top local quality for instructions and PT-BR",
        "",
    ),
)

GEMINI_MODELS: tuple[tuple[str, str], ...] = tuple(
    (spec.model, spec.tier_summary) for spec in GEMINI_QUOTAS
)
GEMINI_NOTE = " Sends text to the Google API."


def hf_cache_dir(env: dict[str, str] | None = None) -> Path:
    environ = os.environ if env is None else env
    if environ.get("HF_HUB_CACHE"):
        return Path(environ["HF_HUB_CACHE"])
    home = (
        Path(environ["HF_HOME"])
        if environ.get("HF_HOME")
        else Path.home() / ".cache" / "huggingface"
    )
    return home / "hub"


def _repo_dir(cache: Path, repo_id: str) -> Path:
    return cache / ("models--" + repo_id.replace("/", "--"))


def gguf_cached(cache: Path, repo_id: str, filename: str) -> bool:
    return any(_repo_dir(cache, repo_id).glob(f"snapshots/*/{filename}"))


def stt_cached(cache: Path, name: str) -> bool:
    return any(cache.glob(f"models--*faster-whisper-{name}"))


def stt_models(cache: Path | None = None) -> list[SttModel]:
    """Known models plus any ``faster-whisper-*`` already in the user's cache."""
    cache = cache if cache is not None else hf_cache_dir()
    models = [SttModel(n, d, stt_cached(cache, n)) for n, d in STT_MODELS]
    known = {m.name for m in models}
    for path in sorted(cache.glob("models--*faster-whisper-*")) if cache.exists() else []:
        name = path.name.rsplit("faster-whisper-", 1)[1]
        if name and name not in known:
            known.add(name)
            models.append(SttModel(name, "Model found in local Hugging Face cache", True))
    return models


def _local_availability_note(cached: bool, _llama_installed: bool) -> str:
    return "ready in cache" if cached else "downloads on first use"


@dataclass(frozen=True, slots=True)
class CatalogSources:
    llama_installed: bool
    cloud_available: bool
    cloud_reason: str = ""
    cache: Path | None = None
    gemini_models: Sequence[str] = ()
    gguf_dirs: Sequence[Path] = ()


def _local_choices(cfg: Config, sources: CatalogSources) -> list[LlmChoice]:
    llama_installed = sources.llama_installed
    cache = sources.cache if sources.cache is not None else hf_cache_dir()
    choices: list[LlmChoice] = []
    missing_llama_reason = "install local support (llm extra)"

    for label, repo, filename, description, _ in LOCAL_LLMS:
        cached = gguf_cached(cache, repo, filename)
        note = _local_availability_note(cached, llama_installed)
        choices.append(
            LlmChoice(
                id=f"local:{repo}/{filename}",
                kind="local",
                label=label,
                description=f"{description} ({note}).",
                repo_id=repo,
                filename=filename,
                available=llama_installed,
                reason="" if llama_installed else missing_llama_reason,
                cached=cached,
            )
        )

    listed_paths = {c.model_path for c in choices if c.model_path}
    for folder in sources.gguf_dirs:
        for gguf in sorted(folder.glob("*.gguf")) if folder.is_dir() else []:
            if str(gguf) in listed_paths:
                continue
            listed_paths.add(str(gguf))
            choices.append(
                LlmChoice(
                    id=f"path:{gguf}",
                    kind="local",
                    label=gguf.stem,
                    description=f"Local GGUF file in {folder}.",
                    model_path=str(gguf),
                    available=llama_installed,
                    reason="" if llama_installed else missing_llama_reason,
                    cached=True,
                )
            )

    configured = cfg.llm.local.model_path.strip()
    if configured and configured not in listed_paths:
        choices.append(
            LlmChoice(
                id=f"path:{configured}",
                kind="local",
                label=Path(configured).stem,
                description="GGUF file configured in config.toml.",
                model_path=configured,
                available=llama_installed and Path(configured).is_file(),
                reason="" if llama_installed else missing_llama_reason,
                cached=True,
            )
        )

    return choices


def llm_choices(cfg: Config, sources: CatalogSources) -> list[LlmChoice]:
    """Rewrite models: local (GGUF) and Gemini/Gemma, with availability and reason."""
    choices = _local_choices(cfg, sources)
    static = dict(GEMINI_MODELS)
    discovered = [m for m in sources.gemini_models if is_allowed_gemini_model(m)]
    if discovered:
        ordered_static = [m for m in static if m in discovered]
        extras = [m for m in discovered if m not in static]
        names = [*ordered_static, *extras]
        if cfg.llm.gemini.model not in names and is_allowed_gemini_model(cfg.llm.gemini.model):
            names.append(cfg.llm.gemini.model)
    else:
        names = [
            *static,
            *sorted(
                m
                for m in {cfg.llm.gemini.model, cfg.llm.gemini.fallback_model}
                if m not in static and is_allowed_gemini_model(m)
            ),
        ]

    for name in names:
        spec = quota_for(name)
        desc = static.get(
            name,
            (
                f"Available on your key · {spec.rpm} req/min · {spec.rpd}/day"
                if name in discovered
                else "Configured in config.toml."
            ),
        )
        choices.append(
            LlmChoice(
                id=f"gemini:{name}",
                kind="gemini",
                label=display_name_for(name),
                description=f"{desc}.{GEMINI_NOTE}",
                gemini_model=name,
                available=sources.cloud_available,
                reason="" if sources.cloud_available else sources.cloud_reason,
            )
        )
    return choices


def current_choice_id(cfg: Config) -> str:
    """Choice ID that the current config represents for rewriting."""
    if cfg.rewrite.backend == "gemini":
        return f"gemini:{cfg.llm.gemini.model}"
    if cfg.llm.local.model_path.strip():
        return f"path:{cfg.llm.local.model_path.strip()}"
    return f"local:{cfg.llm.local.repo_id}/{cfg.llm.local.filename}"
