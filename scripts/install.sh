#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
VENV_DIR="${PROJECT_DIR}/.venv"
WT="${VENV_DIR}/bin/wt"
AUTOSTART_DIR="${HOME}/.config/autostart"
DESKTOP_FILE="${AUTOSTART_DIR}/whisper-transcriber.desktop"
LEGACY_DESKTOP_FILE="${AUTOSTART_DIR}/whisper-daemon.desktop"
ICON_PATH="${PROJECT_DIR}/src/whisper_transcriber/_data/icon.png"
SEND_SIGNAL_SCRIPT="${SCRIPT_DIR}/send_signal.sh"
AUTOSTART_SCRIPT="${SCRIPT_DIR}/autostart.sh"
BIN_DIR="${HOME}/.local/bin"
# ações com atalho no GNOME; cada uma vira ~/.local/bin/wt-<ação> → send_signal.sh <ação>
SHORTCUT_ACTIONS=(dictate ask ask-clipboard)

is_flatpak_sandbox() {
  [[ -f "/.flatpak-info" || -n "${FLATPAK_ID:-}" ]]
}

delegate_to_host_if_needed() {
  if ! is_flatpak_sandbox; then
    return
  fi

  if [[ "${WHISPER_INSTALL_HOST_DELEGATED:-0}" == "1" ]]; then
    return
  fi

  if ! command -v flatpak-spawn >/dev/null 2>&1; then
    echo "Flatpak sandbox detected, but 'flatpak-spawn' is unavailable."
    echo "Run this installer on the host shell and try again."
    exit 1
  fi

  flatpak-spawn --host env WHISPER_INSTALL_HOST_DELEGATED=1 bash "${SCRIPT_DIR}/install.sh" "$@"
  exit $?
}

detect_package_manager() {
  if command -v apt-get >/dev/null 2>&1; then
    echo "apt-get"
    return 0
  fi

  if command -v apt >/dev/null 2>&1; then
    echo "apt"
    return 0
  fi

  return 1
}

run_as_root() {
  if [[ "${EUID}" -eq 0 ]]; then
    "$@"
    return 0
  fi

  if [[ "${WHISPER_INSTALL_HOST_DELEGATED:-0}" == "1" ]] && command -v pkexec >/dev/null 2>&1; then
    if pkexec "$@"; then
      return 0
    fi
  fi

  if command -v sudo >/dev/null 2>&1; then
    if sudo -n true >/dev/null 2>&1; then
      if sudo "$@"; then
        return 0
      fi
    fi

    if [[ -t 0 && -t 1 ]]; then
      if sudo "$@"; then
        return 0
      fi
    fi
  fi

  if command -v pkexec >/dev/null 2>&1; then
    if pkexec "$@"; then
      return 0
    fi
  fi

  return 1
}

require_uv() {
  if ! command -v uv >/dev/null 2>&1; then
    echo "uv is required and was not found."
    echo "Install with:  curl -LsSf https://astral.sh/uv/install.sh | sh   (then open a new terminal)"
    exit 1
  fi
}

check_gpu() {
  if command -v nvidia-smi >/dev/null 2>&1; then
    echo "GPU check: nvidia-smi available"
  else
    echo "Warning: nvidia-smi not found. CPU fallback will be used."
  fi
}

install_system_packages() {
  local package_manager

  package_manager="$(detect_package_manager)" || {
    echo "No supported package manager found (expected apt-get or apt). Skipping system package install."
    return 0
  }

  if ! run_as_root env DEBIAN_FRONTEND=noninteractive "${package_manager}" update; then
    echo "Could not elevate privileges to install system packages. Continuing with existing host dependencies."
    return 0
  fi

  if ! run_as_root env DEBIAN_FRONTEND=noninteractive "${package_manager}" install -y \
    libportaudio2 \
    xdotool \
    xclip \
    wl-clipboard \
    libnotify-bin \
    libayatana-appindicator3-1 \
    build-essential \
    fonts-inter; then
    echo "System package installation failed. Continuing with existing host dependencies."
  fi
}

setup_venv_and_deps() {
  # G9: dependências vêm do pyproject.toml + uv.lock.
  # --inexact: não remove extras já instalados (ex.: wheel CUDA do llama-cpp-python).
  (cd "${PROJECT_DIR}" && uv sync --locked --inexact)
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
print(f"Modelo Whisper '{model}' pronto")
PY
  )
}

ensure_executable_scripts() {
  chmod +x "${SCRIPT_DIR}"/*.sh
}

shortcut_command() {
  echo "${BIN_DIR}/wt-$1"
}

create_shortcut_commands() {
  mkdir -p "${BIN_DIR}"
  local action command
  for action in "${SHORTCUT_ACTIONS[@]}"; do
    command="$(shortcut_command "${action}")"
    printf '#!/usr/bin/env bash\nexec "%s" %s\n' "${SEND_SIGNAL_SCRIPT}" "${action}" >"${command}"
    chmod +x "${command}"
  done
}

create_autostart_entry() {
  mkdir -p "${AUTOSTART_DIR}"
  rm -f "${LEGACY_DESKTOP_FILE}"
  cat >"${DESKTOP_FILE}" <<EOF
[Desktop Entry]
Version=1.0
Type=Application
Name=Whisper Transcriber
Comment=Ditado por voz local (wt run --tray)
Exec=${AUTOSTART_SCRIPT}
Path=${PROJECT_DIR}
Icon=${ICON_PATH}
Hidden=false
NoDisplay=false
X-GNOME-Autostart-enabled=true
StartupNotify=false
EOF
}

configure_gnome_shortcut() {
  if ! command -v gsettings >/dev/null 2>&1; then
    return 0
  fi

  local schema="org.gnome.settings-daemon.plugins.media-keys"
  local custom_schema="${schema}.custom-keybinding"
  local base="/org/gnome/settings-daemon/plugins/media-keys/custom-keybindings"

  if ! gsettings list-schemas 2>/dev/null | grep -q "${schema}"; then
    return 0
  fi

  # Combos da config, um por linha na ordem de SHORTCUT_ACTIONS ("" = sem atalho).
  local combos
  combos="$(cd "${PROJECT_DIR}" && uv run python -c '
from whisper_transcriber.config import load_config
from whisper_transcriber.desktop.hotkey_spec import parse_hotkey, to_gsettings
keys = load_config().hotkeys
for combo in (keys.dictate, keys.ask, keys.ask_clipboard):
    print(to_gsettings(parse_hotkey(combo)) if combo.strip() else "")
' 2>/dev/null)" || combos="$(printf '%s\n' "<Control><Shift>space" "<Control><Shift><Alt>space" "<Control><Shift><Alt>c")"
  local -a bindings
  mapfile -t bindings <<<"${combos}"

  local -A names=([dictate]="ditar" [ask]="perguntar" [ask-clipboard]="perguntar com o clipboard")
  local i action path binding current updated
  for i in "${!SHORTCUT_ACTIONS[@]}"; do
    action="${SHORTCUT_ACTIONS[$i]}"
    binding="${bindings[$i]:-}"
    [[ -n "${binding}" ]] || continue
    if [[ "${action}" == "dictate" ]]; then
      path="${base}/whisper-transcriber/"
    else
      path="${base}/whisper-transcriber-${action}/"
    fi

    current="$(gsettings get "${schema}" custom-keybindings 2>/dev/null || echo "@as []")"
    if [[ "${current}" != *"'${path}'"* ]]; then
      if [[ "${current}" == "@as []" || "${current}" == "[]" ]]; then
        gsettings set "${schema}" custom-keybindings "['${path}']"
      else
        updated="$(echo "${current}" | sed "s|]$|, '${path}']|")"
        gsettings set "${schema}" custom-keybindings "${updated}"
      fi
    fi
    gsettings set "${custom_schema}:${path}" name "Whisper Transcriber: ${names[${action}]}"
    gsettings set "${custom_schema}:${path}" command "$(shortcut_command "${action}")"
    gsettings set "${custom_schema}:${path}" binding "${binding}"
  done
}

start_app_now() {
  # Os logs vão para o user_log_dir (`wt logs --path`); a 2ª instância só repassa `show`.
  nohup "${WT}" run --tray >/dev/null 2>&1 &
}

main() {
  delegate_to_host_if_needed "$@"
  require_uv
  check_gpu
  install_system_packages
  setup_venv_and_deps
  download_model || echo "Failed to download model now; the app will download it on first use."
  ensure_executable_scripts
  create_shortcut_commands
  create_autostart_entry
  configure_gnome_shortcut
  start_app_now
  "${WT}" doctor || true
  echo "Whisper Transcriber installed. Dictate: Ctrl+Shift+Space; ask: Ctrl+Shift+Alt+Space."
  echo "Voice answers: ${WT} tts download (Piper voice pt_BR-faber-medium, ~63 MB; tts extra)."
}

main "$@"
