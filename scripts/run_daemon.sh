#!/usr/bin/env bash
# Obsoleto (mantido por 1 versão): o listener de atalhos agora roda dentro de `wt run`.
# Equivale a `wt run --tray`.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
echo "run_daemon.sh is deprecated; use 'wt run --tray'." >&2
exec "${SCRIPT_DIR}/run_popup.sh" --tray "$@"
