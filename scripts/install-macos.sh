#!/usr/bin/env bash
# [M] Instalação no macOS 14+ (Apple Silicon). Não precisa de sudo nem de Homebrew:
# o PortAudio vem dentro da wheel do sounddevice e o Piper embute o espeak-ng.
#
#   bash scripts/install-macos.sh                 # dictation and history
#   WHISPER_MAC_EXTRAS="llm tts" bash scripts/install-macos.sh   # + Perguntar local (Metal) e voz
#
# Variáveis: WHISPER_MAC_EXTRAS (extras do pyproject, separados por espaço),
#            WHISPER_SKIP_MODEL_DOWNLOAD=1 (não baixa o modelo Whisper agora).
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
  # LLM local com Metal: a wheel do llama-cpp-python é compilada com GGML_METAL (precisa das
  # Xcode Command Line Tools: xcode-select --install).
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
