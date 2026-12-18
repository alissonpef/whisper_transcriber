#!/usr/bin/env bash
# [L] Comando do autostart (.desktop criado pelo install.sh): inicia o app na bandeja.
# A instância única é garantida pelo IPC: se o app já roda, `wt run` repassa `show` e sai.
# O autostart também pode ser gerenciado por `wt autostart enable|disable|status`.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "${SCRIPT_DIR}/run_popup.sh" --tray
