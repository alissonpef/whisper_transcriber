#!/usr/bin/env bash
# Compatibility launcher for existing Linux shortcuts.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [[ -f "/.flatpak-info" || -n "${FLATPAK_ID:-}" ]]; then
  exec flatpak-spawn --host "${PROJECT_DIR}/.venv/bin/wt" run "$@"
fi

if [[ -x "${PROJECT_DIR}/.venv/bin/wt" ]]; then
  exec "${PROJECT_DIR}/.venv/bin/wt" run "$@"
fi
exec uv run --project "${PROJECT_DIR}" wt run "$@"
