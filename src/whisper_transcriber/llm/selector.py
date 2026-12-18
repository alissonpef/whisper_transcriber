"""Runtime rewrite model selector (menu next to the Rewrite button).

Switching applies immediately to rewriting (``controller.llm``) and is saved to ``config.toml``.
The **Ask** model keeps the configured one until restart (it holds its own client).
Choosing Gemini sends the rewrite **text** to Google, so it asks for confirmation once per session.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from whisper_transcriber.catalog import CatalogSources, LlmChoice, current_choice_id, llm_choices
from whisper_transcriber.config import Config
from whisper_transcriber.llm.base import LLMClient
from whisper_transcriber.logging_setup import get_logger, redacted_exception

log = get_logger("llm.selector")

Updates = Mapping[str, Mapping[str, Any]]


@dataclass(slots=True)
class SelectorServices:
    make_local: Callable[[Config], LLMClient | None]
    make_cloud: Callable[[Config], LLMClient | None]
    confirm_cloud: Callable[[], bool]
    save: Callable[[Updates], None]
    llama_installed: Callable[[], bool]
    cloud_status: Callable[[], tuple[bool, str]]
    initial: LLMClient | None = None
    discover_gemini: Callable[[], list[str]] | None = None
    gguf_dirs: Sequence[Path] = ()
    quota_tracker: Any = None


class RewriteSelector:
    def __init__(
        self,
        cfg: Config,
        controller: Any,
        services: SelectorServices,
    ) -> None:
        self.cfg = cfg
        self.controller = controller
        self._make_local = services.make_local
        self._make_cloud = services.make_cloud
        self._confirm_cloud = services.confirm_cloud
        self._save = services.save
        self._llama_installed = services.llama_installed
        self._cloud_status = services.cloud_status
        self._discover_gemini = services.discover_gemini
        self._gguf_dirs = list(services.gguf_dirs)
        self._quota_tracker = services.quota_tracker
        self.gemini_models: list[str] = []
        self._clients: dict[str, LLMClient] = {}
        self._cloud_confirmed = False
        self.current_id = current_choice_id(cfg)
        if services.initial is not None:
            self._clients[self.current_id] = services.initial

    def choices(self) -> list[LlmChoice]:
        cloud_ok, reason = self._cloud_status()
        return llm_choices(
            self.cfg,
            CatalogSources(
                llama_installed=self._llama_installed(),
                cloud_available=cloud_ok,
                cloud_reason=reason,
                gemini_models=self.gemini_models,
                gguf_dirs=self._gguf_dirs,
            ),
        )

    def refresh_gemini(self) -> bool:
        """Query models visible to the API key (blocks on network: call outside the Tk thread).

        If it fails or returns empty, keeps the static catalog. Returns ``True`` if updated.
        """
        if self._discover_gemini is None or not self._cloud_status()[0]:
            return False
        try:
            found = self._discover_gemini()
        except Exception as exc:  # Keep Gemini catalog refresh failures inside this boundary.
            log.info(
                "Gemini catalog refresh failed (%s)",
                type(exc).__name__,
                exc_info=redacted_exception(exc),
            )
            return False
        if not found:
            return False
        self.gemini_models = list(found)
        return True

    def select(self, choice_id: str) -> tuple[bool, str]:
        """Switch the rewrite model. Returns ``(ok, user_message)``."""
        choice = next((c for c in self.choices() if c.id == choice_id), None)
        if choice is None:
            return False, "Model not found"
        if not choice.available:
            return False, f"{choice.label}: {choice.reason or 'unavailable'}"
        if choice_id == self.current_id and self.controller.llm is not None:
            return True, f"Rewrite already uses {choice.label}"
        if choice.kind == "gemini" and not self._cloud_confirmed:
            if not self._confirm_cloud():
                return False, "Keeping previous model"
            self._cloud_confirmed = True
        client = self._clients.get(choice_id)
        if client is None:
            client = self._prepare_client(choice)
            if client is None:
                return False, f"{choice.label}: could not prepare the model"
            self._clients[choice_id] = client
        self.controller.llm = client
        self.current_id = choice_id
        self._apply_to_config(choice)
        log.info("rewrite model: %s (%s)", choice.label, choice.kind)
        return True, f"Rewrite will use {choice.label}"

    def _prepare_client(self, choice: LlmChoice) -> LLMClient | None:
        # Preparing an unavailable model must leave the active configuration intact.
        trial = copy.deepcopy(self.cfg)
        if choice.kind == "gemini":
            trial.llm.gemini.model = choice.gemini_model
            trial.rewrite.backend = "gemini"
            return self._make_cloud(trial)

        trial.rewrite.backend = "local"
        local = trial.llm.local
        local.model_path = choice.model_path
        if not local.model_path:
            if local.repo_id != choice.repo_id:
                local.revision = ""
            local.repo_id = choice.repo_id
            local.filename = choice.filename
        return self._make_local(trial)

    def _apply_to_config(self, choice: LlmChoice) -> None:
        updates: dict[str, dict[str, Any]] = {}
        if choice.kind == "gemini":
            self.cfg.rewrite.backend = "gemini"
            self.cfg.llm.gemini.model = choice.gemini_model
            updates = {
                "rewrite": {"backend": "gemini"},
                "llm.gemini": {"model": choice.gemini_model},
            }
        else:
            self.cfg.rewrite.backend = "local"
            if choice.model_path:
                self.cfg.llm.local.model_path = choice.model_path
                updates = {
                    "rewrite": {"backend": "local"},
                    "llm.local": {"model_path": choice.model_path},
                }
            else:
                local = self.cfg.llm.local
                clear_revision = bool(local.revision and local.repo_id != choice.repo_id)
                local.model_path = ""
                local.repo_id = choice.repo_id
                local.filename = choice.filename
                updates = {
                    "rewrite": {"backend": "local"},
                    "llm.local": {
                        "repo_id": choice.repo_id,
                        "filename": choice.filename,
                        "model_path": "",
                    },
                }
                if clear_revision:
                    local.revision = ""
                    updates["llm.local"]["revision"] = ""
        try:
            self._save(updates)
        except Exception as exc:  # Keep model settings write failures inside this boundary.
            log.warning(
                "Model settings write failed (%s)",
                type(exc).__name__,
                exc_info=redacted_exception(exc),
            )
