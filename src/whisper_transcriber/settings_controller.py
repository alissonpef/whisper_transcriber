"""Connects the settings window and model menu to the running app.

Kept out of :mod:`runtime` for testability: anything touching Tk, network, or disk is
passed in as a parameter. Switching the rewrite model applies immediately; everything else
(STT model, microphone, hotkeys, etc.) is saved to ``config.toml`` and takes effect on next
launch, with an option to restart now.
"""

from __future__ import annotations

import subprocess
import sys
import threading
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from whisper_transcriber.catalog import LlmChoice, stt_models
from whisper_transcriber.config import Config, init_config_file
from whisper_transcriber.config_edit import update_config_file
from whisper_transcriber.desktop.doctor import module_installed
from whisper_transcriber.llm.base import LLMClient
from whisper_transcriber.llm.gemini import all_api_keys_from_env, api_key_from_env, build_gemini
from whisper_transcriber.llm.local_llama import LocalLlama
from whisper_transcriber.llm.quota import GeminiQuotaTracker, key_label
from whisper_transcriber.llm.selector import RewriteSelector
from whisper_transcriber.logging_setup import get_logger, redacted_exception
from whisper_transcriber.ui.settings_model import (
    SettingsChoices,
    SettingsValues,
    config_updates,
    validate_hotkeys,
)

log = get_logger("settings")

RESTART_DELAY_S = 4


def cloud_status(cfg: Config, env: Mapping[str, str] | None = None) -> tuple[bool, str]:
    """``(Gemini usable?, reason if not)``. Does not import the SDK or make network calls."""

    if cfg.privacy.offline:
        return False, "offline mode"
    if not cfg.llm.gemini.enabled:
        return False, "disabled in config.toml"
    if api_key_from_env(cfg.llm.gemini, env) is None:
        return False, f"configure the {cfg.llm.gemini.api_key_env} key"
    if not module_installed("google.genai"):
        return False, "install cloud support (cloud extra)"
    return True, ""


def make_local(trial: Config) -> LLMClient | None:

    raw = trial.llm.local.model_path
    path = trial.expand(raw, Path()) if raw.strip() else None
    client = LocalLlama(trial.llm.local, offline=trial.privacy.offline, model_path=path)
    return client if client.available() else None


def make_cloud(trial: Config, **kwargs: Any) -> LLMClient | None:

    return build_gemini(trial, **kwargs)


def initial_rewrite_llm(cfg: Config, **cloud_kwargs: Any) -> LLMClient | None:
    """Initial rewrite client: tries the configured one and falls back to the other backend."""
    if cfg.rewrite.backend == "gemini":
        client = make_cloud(cfg, **cloud_kwargs)
        if client is not None:
            return client
        log.info("Gemini rewrite unavailable; trying local model")
        if cfg.llm.local.enabled:
            local_client = make_local(cfg)
            if local_client is not None:
                return local_client
        return None

    if cfg.llm.local.enabled:
        client = make_local(cfg)
        if client is not None:
            return client
    cloud_client = make_cloud(cfg, **cloud_kwargs)
    if cloud_client is not None:
        log.info("local LLM unavailable; using Gemini for rewrite")
        return cloud_client
    log.info("no LLM available; rewrite disabled")
    return None


def save_updates(cfg: Config, updates: Mapping[str, Mapping[str, Any]]) -> Path:
    path = cfg.source or cfg.paths.config_file
    if not path.exists():
        init_config_file(cfg.paths)  # Seed the file with documented defaults.
    return update_config_file(path, updates)


def spawn_restart(
    args: Sequence[str],
    *,
    popen: Callable[..., Any] = subprocess.Popen,
    executable: str | None = None,
    delay_s: int = RESTART_DELAY_S,
) -> None:
    """Schedule a new ``whisper_transcriber`` in ``delay_s`` seconds, detached from this process."""
    code = (
        "import subprocess, sys, time\n"
        f"time.sleep({int(delay_s)})\n"
        "subprocess.Popen([sys.executable, '-m', 'whisper_transcriber', *sys.argv[1:]])\n"
    )
    kwargs: dict[str, Any] = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL}
    kwargs["stderr"] = subprocess.DEVNULL
    if sys.platform == "win32":
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(
            subprocess, "DETACHED_PROCESS", 0
        )
        kwargs["creationflags"] = flags | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        kwargs["start_new_session"] = True
    popen([executable or sys.executable, "-c", code, *args], **kwargs)


def restart_args(argv: Sequence[str]) -> list[str]:
    """Current ``wt`` arguments without ``--record`` (a recording should not auto-restart)."""
    args = [a for a in argv if a != "--record"]
    return args or ["run"]


class SettingsController:
    """Opens the settings window, applies live model selection, and saves/restarts."""

    def __init__(  # noqa: PLR0913 (explicit DI hooks)
        self,
        cfg: Config,
        view: Any,
        controller: Any,
        selector: RewriteSelector,
        *,
        quit_app: Callable[[], None],
        microphones: Callable[[], list[str]],
        argv: Sequence[str] = (),
        restart: Callable[[Sequence[str]], None] = spawn_restart,
        save: Callable[[Config, Mapping[str, Mapping[str, Any]]], Any] = save_updates,
        quota_tracker: GeminiQuotaTracker | None = None,
    ) -> None:
        self.cfg = cfg
        self.view = view
        self.controller = controller
        self.selector = selector
        self._quit = quit_app
        self._microphones = microphones
        self._argv = list(argv)
        self._restart = restart
        self._save = save
        self._quota_tracker = quota_tracker

    # --- menu 🧠 -----------------------------------------------------------------
    def attach(self) -> None:
        self.view.set_rewrite_models(
            lambda: (self.selector.choices(), self.selector.current_id), self.select_model
        )
        set_quota = getattr(self.view, "set_quota_source", None)
        if callable(set_quota) and self._quota_tracker is not None:
            set_quota(self._quota_summary)
        self.view.on_settings = self.open_settings
        self.ensure_active_model()
        self.refresh_label()
        self.refresh_discovery()

    def ensure_active_model(self) -> None:
        """Ensure an active model and consistent label when any backend is available."""
        choices = self.selector.choices()
        llm = self.controller.llm
        if llm is not None:
            want_cloud = bool(getattr(llm, "is_cloud", False))
            current = next((c for c in choices if c.id == self.selector.current_id), None)
            if current is None or (current.kind == "gemini") != want_cloud or not current.available:
                kind = "gemini" if want_cloud else "local"
                match = next((c for c in choices if c.kind == kind and c.available), None)
                if match is not None:
                    self.selector.current_id = match.id
            return

        # Without an active LLM, try cached local, local, then Gemini.
        ordered = sorted(
            (c for c in choices if c.available),
            key=lambda c: 0 if c.kind == "local" and c.cached else (1 if c.kind == "local" else 2),
        )
        for choice in ordered:
            ok, _msg = self.selector.select(choice.id)
            if ok:
                return

    def _quota_summary(self, model: str) -> str:
        if self._quota_tracker is None:
            return ""

        keys = all_api_keys_from_env(self.cfg.llm.gemini)
        if not keys:
            return ""
        return self._quota_tracker.model_summary(model, keys).menu_badge()

    def _gemini_quota_snapshot(self) -> dict[str, Any]:

        keys = all_api_keys_from_env(self.cfg.llm.gemini)
        models = [c.gemini_model for c in self.selector.choices() if c.kind == "gemini"]
        summaries = (
            [self._quota_tracker.model_summary(m, keys) for m in models]
            if self._quota_tracker is not None
            else []
        )
        return {
            "keys": [key_label(i, k) for i, k in enumerate(keys)],
            "summaries": summaries,
            "on_reset": self._quota_tracker.reset if self._quota_tracker is not None else None,
        }

    def refresh_label(self) -> None:
        current = next(
            (c for c in self.selector.choices() if c.id == self.selector.current_id), None
        )
        active = self.controller.llm is not None
        self.view.set_rewrite_model_label(self._short(current) if current and active else "")

    @staticmethod
    def _short(choice: LlmChoice) -> str:
        return choice.label.replace("Gemini · ", "").replace(" (default)", "")

    def refresh_discovery(self) -> None:
        """Ask Gemini which models the API key can see, without blocking the UI."""
        threading.Thread(target=self.selector.refresh_gemini, daemon=True).start()

    def select_model(self, choice_id: str) -> None:
        ok, message = self.selector.select(choice_id)
        self.view.notify_status(message, "info" if ok else "error")
        self.refresh_label()

    def open_settings(self) -> None:
        choices = self.selector.choices()
        current = next((c for c in choices if c.id == self.selector.current_id), None)
        self.view.show_settings(
            values=SettingsValues.from_config(self.cfg, rewrite_choice=current),
            choices=SettingsChoices(
                stt_models=stt_models(),
                llm_choices=choices,
                current_choice_id=self.selector.current_id,
                microphones=self._microphones(),
                gemini_quota=self._gemini_quota_snapshot(),
            ),
            os_name=self.cfg.os_name,
            on_save=self.apply,
        )
        self.refresh_discovery()  # Refresh the list before the next opening.

    def apply(self, values: SettingsValues, restart: bool) -> str | None:
        """Called by the settings window. Returns an error message, or ``None`` on success."""
        error = validate_hotkeys(values.hotkeys, self.cfg.os_name)
        if error:
            return error
        choice = values.rewrite_choice
        if choice is not None and choice.id != self.selector.current_id:
            ok, message = self.selector.select(choice.id)  # Applies immediately and persists.
            if not ok:
                return message
            self.refresh_label()
        self.cfg.llm.gemini.auto_rotate = values.gemini_auto_rotate
        values.rewrite_choice = None
        updates = config_updates(self.cfg, values)
        if updates:
            try:
                self._save(self.cfg, updates)
            except Exception as exc:  # Keep settings write failures inside this boundary.
                log.warning(
                    "Settings write failed (%s)",
                    type(exc).__name__,
                    exc_info=redacted_exception(exc),
                )
                return f"Could not save config.toml: {exc}"
        if restart:
            self.view.notify_status("Restarting…", "info")
            self._restart(restart_args(self._argv))
            self.view.scheduler(self._quit)
        elif updates:
            self.view.notify_status("Saved — takes effect on next launch", "info")
        return None
