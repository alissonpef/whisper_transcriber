#!/usr/bin/env bash
# [L] Autostart command (.desktop created by install.sh): launches the app in the tray.
# Single instance is enforced via IPC: if already running, `wt run` forwards `show` and exits.
# Autostart can also be managed with `wt autostart enable|disable|status`.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "${SCRIPT_DIR}/run_popup.sh" --tray
