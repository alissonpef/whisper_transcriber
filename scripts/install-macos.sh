#!/usr/bin/env bash
# [M] Installer for macOS 14+ (Apple Silicon). Requires neither sudo nor Homebrew:
# PortAudio is bundled in the sounddevice wheel and Piper bundles espeak-ng.
#
#   bash scripts/install-macos.sh                 # dictation and history
#   WHISPER_MAC_EXTRAS="llm tts" bash scripts/install-macos.sh   # + local Ask (Metal) and voice
#
# Env vars: WHISPER_MAC_EXTRAS (space-separated pyproject extras),
#           WHISPER_SKIP_MODEL_DOWNLOAD=1 (skip downloading the Whisper model now).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
WT="${PROJECT_DIR}/.venv/bin/wt"
EXTRAS="${WHISPER_MAC_EXTRAS:-}"

check_platform() {
  if [[ "$(uname -s)" != "Darwin" ]]; then
    echo "This installer is for macOS only. On Linux use scripts/install.sh." >&2
    exit 1
  fi
  local major arch
  major="$(sw_vers -productVersion | cut -d. -f1)"
  arch="$(uname -m)"
  if [[ "${arch}" != "arm64" ]]; then
    echo "Intel Macs are not supported (onnxruntime only publishes arm64 wheels for macOS 14+)." >&2
    exit 1
  fi
  if [[ "${major}" -lt 14 ]]; then
    echo "macOS 14 (Sonoma) or newer is required (detected: $(sw_vers -productVersion))." >&2
    exit 1
  fi
}

require_uv() {
  if ! command -v uv >/dev/null 2>&1; then
    echo "uv is required and was not found."
    echo "Install with:  curl -LsSf https://astral.sh/uv/install.sh | sh   (then open a new terminal)"
    exit 1
  fi
}

sync_deps() {
  local args=(--locked --inexact)
  local extra
  for extra in ${EXTRAS}; do
    args+=(--extra "${extra}")
  done
  # Local LLM with Metal: build the llama-cpp-python wheel with GGML_METAL
  # (requires Xcode Command Line Tools: xcode-select --install).
  if [[ " ${EXTRAS} " == *" llm "* ]]; then
    (cd "${PROJECT_DIR}" && CMAKE_ARGS="-DGGML_METAL=on" uv sync "${args[@]}")
  else
    (cd "${PROJECT_DIR}" && uv sync "${args[@]}")
  fi
}

download_model() {
  if [[ "${WHISPER_SKIP_MODEL_DOWNLOAD:-0}" == "1" ]]; then
    echo "Skipping model download (WHISPER_SKIP_MODEL_DOWNLOAD=1)."
    return 0
  fi
  (cd "${PROJECT_DIR}" && uv run python - <<'PY'
from faster_whisper.utils import download_model
from whisper_transcriber.config import load_config

model = load_config().stt.model
download_model(model)
print(f"Whisper model '{model}' ready")
PY
  )
}

print_permissions_help() {
  cat <<'EOF'

Permissions (System Settings -> Privacy & Security). Authorize the app that runs
whisper-transcriber (Terminal, iTerm, or VS Code), not the venv "python":
  - Accessibility       (paste text with Cmd+V and global hotkeys)
  - Input Monitoring    (global hotkeys)
  - Microphone          (recording)
Without Accessibility the app still works: text goes to the clipboard and you paste with Cmd+V.
Alternative hotkey without permissions: `wt trigger dictate` (Apple Shortcuts, skhd, etc.).

Hotkeys: dictate Ctrl+Shift+Space · ask Ctrl+Shift+Option+Space
Start now:        wt run
Start on login:   wt autostart enable   (LaunchAgent; permissions may be requested again)
Voice answers:    wt tts download       (requires the tts extra)
EOF
}

main() {
  check_platform
  require_uv
  sync_deps
  download_model || echo "Failed to download model now; the app will download it on first use."
  chmod +x "${SCRIPT_DIR}"/*.sh
  "${WT}" doctor || true
  print_permissions_help
}

main "$@"
