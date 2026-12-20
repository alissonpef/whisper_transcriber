"""Runtime rewrite model switching."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tests.fakes import FakeLLM
from whisper_transcriber.config import Config
from whisper_transcriber.llm.selector import RewriteSelector, SelectorServices

QWEN3 = "local:unsloth/Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_K_M.gguf"


class Controller:
    llm: Any = None


def make(
    tmp_path: Path, *, llama: bool = True, cloud: bool = True, confirm: bool = True
) -> tuple[RewriteSelector, Controller, list[Any], list[str]]:
    controller = Controller()
    saved: list[Any] = []
    built: list[str] = []

    def make_local(cfg: Config) -> Any:
        built.append(f"local:{cfg.llm.local.repo_id}")
        return FakeLLM(["x"], name="local")

    def make_cloud(cfg: Config) -> Any:
        built.append(f"gemini:{cfg.llm.gemini.model}")
        return FakeLLM(["x"], name="gemini", is_cloud=True)

    cfg = Config()
    selector = RewriteSelector(
        cfg,
        controller,
        SelectorServices(
            make_local=make_local,
            make_cloud=make_cloud,
            confirm_cloud=lambda: confirm,
            save=saved.append,
            llama_installed=lambda: llama,
            cloud_status=lambda: (cloud, "" if cloud else "set GEMINI_API_KEY"),
        ),
    )
    return selector, controller, saved, built


def test_switch_to_local_model_updates_controller_and_saves(tmp_path: Path) -> None:
    selector, controller, saved, built = make(tmp_path)
    ok, msg = selector.select(QWEN3)
    assert ok and "Qwen3.5" in msg
    assert controller.llm is not None and built == ["local:unsloth/Qwen3.5-4B-GGUF"]
    assert saved[-1]["llm.local"]["repo_id"] == "unsloth/Qwen3.5-4B-GGUF"
    assert selector.cfg.llm.local.filename == "Qwen3.5-4B-Q4_K_M.gguf"
    first = controller.llm
    selector.select("gemini:gemini-3.5-flash-lite")
    selector.select(QWEN3)
    assert controller.llm is first and built.count("local:unsloth/Qwen3.5-4B-GGUF") == 1


def test_unavailable_models_are_refused_with_reason(tmp_path: Path) -> None:
    selector, controller, saved, _ = make(tmp_path, llama=False, cloud=False)
    ok, msg = selector.select(QWEN3)
    assert not ok and "llm" in msg
    ok, msg = selector.select("gemini:gemini-3.5-flash-lite")
    assert not ok and "GEMINI_API_KEY" in msg
    assert controller.llm is None and saved == []


def test_gemini_asks_confirmation_once_and_can_be_declined(tmp_path: Path) -> None:
    selector, controller, saved, _ = make(tmp_path, confirm=False)
    ok, _ = selector.select("gemini:gemini-3.5-flash-lite")
    assert not ok and controller.llm is None and saved == []  # Nothing switched or saved.

    selector, controller, saved, _ = make(tmp_path, confirm=True)
    asked: list[int] = []
    selector._confirm_cloud = lambda: asked.append(1) or True  # type: ignore[method-assign]
    assert selector.select("gemini:gemini-3.5-flash-lite")[0]
    assert selector.select("gemini:gemini-3.1-flash-lite")[0]
    assert asked == [1]  # Prompt only the first time.
    assert saved[-1] == {
        "rewrite": {"backend": "gemini"},
        "llm.gemini": {"model": "gemini-3.1-flash-lite"},
    }


def test_save_failure_does_not_undo_the_switch(tmp_path: Path) -> None:
    selector, controller, _, _ = make(tmp_path)

    def boom(_: Any) -> None:
        raise OSError("disk full")

    selector._save = boom  # type: ignore[assignment]
    assert selector.select(QWEN3)[0] and controller.llm is not None


def test_switching_model_repositories_clears_the_old_revision(tmp_path: Path) -> None:
    selector, controller, saved, _ = make(tmp_path)
    selector.cfg.llm.local.revision = "1" * 40

    ok, _ = selector.select(QWEN3)

    assert ok and controller.llm is not None
    assert selector.cfg.llm.local.revision == ""
    assert saved[-1]["llm.local"]["revision"] == ""
