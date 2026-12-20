#!/usr/bin/env bash
# Deprecated (kept for one release): the hotkey listener now runs inside `wt run`.
# Equivalent to `wt run --tray`.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
echo "run_daemon.sh is deprecated; use 'wt run --tray'." >&2
exec "${SCRIPT_DIR}/run_popup.sh" --tray "$@"
