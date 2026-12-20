#!/usr/bin/env bash
# [L] DE shortcut command (GNOME Wayland via gsettings, RF-33).
# Usage: send_signal.sh [dictate|ask|ask-clipboard]   (default: dictate)
# Fast path: SIGUSR1 (dictate) / SIGUSR2 (ask) sent directly without starting Python.
# Fallback: `wt trigger <action>`, which forwards via IPC (dictate also starts the app if not
# running). ask-clipboard has no signal and always goes through IPC.
set -uo pipefail

ACTION="${1:-dictate}"
case "${ACTION}" in
  dictate) SIGNAL="USR1" ;;
  ask) SIGNAL="USR2" ;;
  ask-clipboard) SIGNAL="" ;;
  *)
    echo "usage: $(basename "$0") [dictate|ask|ask-clipboard]" >&2
    exit 1
    ;;
esac

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Matches whisper_transcriber/paths.py::_runtime_dir.
if [[ "${XDG_RUNTIME_DIR:-}" == /* ]]; then
  RUNTIME_DIR="${XDG_RUNTIME_DIR}/whisper-transcriber"
else
  RUNTIME_DIR="${TMPDIR:-/tmp}/whisper-transcriber-$(id -u)"
fi
PID_FILE="${RUNTIME_DIR}/app.pid"

# Only signal the PID if it still belongs to whisper-transcriber: a recycled PID
# would receive SIGUSR1/2, whose default action terminates the process.
if [[ -n "${SIGNAL}" && -r "${PID_FILE}" ]]; then
  pid="$(tr -cd '0-9' < "${PID_FILE}")"
  if [[ -n "${pid}" && -r "/proc/${pid}/cmdline" ]] \
    && tr '\0' ' ' < "/proc/${pid}/cmdline" | grep -Eq 'whisper_transcriber|whisper-transcriber|/wt( |$)'; then
    if kill "-${SIGNAL}" "${pid}" 2>/dev/null; then
      exit 0
    fi
  fi
fi

if [[ -x "${PROJECT_DIR}/.venv/bin/wt" ]]; then
  exec "${PROJECT_DIR}/.venv/bin/wt" trigger "${ACTION}"
elif command -v wt >/dev/null 2>&1; then
  exec wt trigger "${ACTION}"
else
  exec uv run --project "${PROJECT_DIR}" wt trigger "${ACTION}"
fi
