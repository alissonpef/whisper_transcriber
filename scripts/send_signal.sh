#!/usr/bin/env bash
# [L] Comando dos atalhos do DE (GNOME Wayland via gsettings, RF-33).
# Uso: send_signal.sh [dictate|ask|ask-clipboard]   (padrão: dictate)
# Caminho rápido: SIGUSR1 (ditar) / SIGUSR2 (perguntar) ao app, sem subir Python.
# Senão: `wt trigger <ação>`, que repassa via IPC (ditar também inicia o app se ele não
# estiver rodando). ask-clipboard não tem sinal: vai sempre pelo IPC.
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

# Mesma regra de whisper_transcriber/paths.py::_runtime_dir.
if [[ "${XDG_RUNTIME_DIR:-}" == /* ]]; then
  RUNTIME_DIR="${XDG_RUNTIME_DIR}/whisper-transcriber"
else
  RUNTIME_DIR="${TMPDIR:-/tmp}/whisper-transcriber-$(id -u)"
fi
PID_FILE="${RUNTIME_DIR}/app.pid"

# O PID só é usado se o processo ainda for o whisper-transcriber: um PID reciclado
# receberia SIGUSR1/2, cuja ação padrão é encerrar o processo.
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
