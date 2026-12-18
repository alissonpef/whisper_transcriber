"""Carrega o código legado (``4f9a3f2``) de ``tests/legacy/_snapshot`` como pacote ``src``."""

from __future__ import annotations

import importlib
import logging
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import pytest

SNAPSHOT = Path(__file__).resolve().parent / "_snapshot"


def _purge_legacy_modules() -> None:
    for name in list(sys.modules):
        if name == "src" or name.startswith("src."):
            del sys.modules[name]


@pytest.fixture
def legacy(monkeypatch: pytest.MonkeyPatch) -> Iterator[ModuleType]:
    """Importa ``src`` do snapshot (depois do HOME isolado pelo conftest raiz)."""
    _purge_legacy_modules()
    monkeypatch.syspath_prepend(str(SNAPSHOT))
    src = importlib.import_module("src")

    yield src
    for logger in logging.Logger.manager.loggerDict.values():
        if isinstance(logger, logging.Logger) and logger.name.startswith("src."):
            for handler in list(logger.handlers):
                handler.close()
                logger.removeHandler(handler)
    _purge_legacy_modules()
