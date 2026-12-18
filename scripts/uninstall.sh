#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
AUTOSTART_FILES=(
  "${HOME}/.config/autostart/whisper-transcriber.desktop"
  "${HOME}/.config/autostart/whisper-daemon.desktop"
)
SHORTCUT_COMMANDS=(
  "${HOME}/.local/bin/wt-dictate"
  "${HOME}/.local/bin/wt-ask"
  "${HOME}/.local/bin/wt-ask-clipboard"
)
LOGS_DIR="${HOME}/.local/share/whisper-transcriber"
MODEL_CACHE_DIR_HF="${HOME}/.cache/huggingface/hub"
MODEL_CACHE_DIR_FW="${HOME}/.cache/faster-whisper"

remove_autostart() {
  rm -f "${AUTOSTART_FILES[@]}" "${SHORTCUT_COMMANDS[@]}"
}

stop_daemon() {
  pkill -f "bin/wt run" || true
  pkill -f "python.*whisper_transcriber run" || true
  # v1
  pkill -f "python.*src.hotkey_daemon" || true
  pkill -f "python.*src.transcriber_popup" || true
  rm -f /tmp/whisper_daemon.lock /tmp/whisper_popup.lock
}

remove_gnome_shortcut() {
  if ! command -v gsettings >/dev/null 2>&1; then
    return 0
  fi

  local schema="org.gnome.settings-daemon.plugins.media-keys"
  local base="/org/gnome/settings-daemon/plugins/media-keys/custom-keybindings"
  local name custom_path current updated kb_schema
  for name in whisper-transcriber whisper-transcriber-ask whisper-transcriber-ask-clipboard; do
    custom_path="${base}/${name}/"
    current="$(gsettings get "${schema}" custom-keybindings 2>/dev/null || echo "@as []")"
    if [[ "${current}" == *"'${custom_path}'"* ]]; then
      updated="$(echo "${current}" | sed "s|, '${custom_path}'||g; s|'${custom_path}', ||g; s|'${custom_path}'||g")"
      gsettings set "${schema}" custom-keybindings "${updated}" 2>/dev/null || true
      kb_schema="${schema}.custom-keybinding:${custom_path}"
      gsettings reset "${kb_schema}" name 2>/dev/null || true
      gsettings reset "${kb_schema}" command 2>/dev/null || true
      gsettings reset "${kb_schema}" binding 2>/dev/null || true
    fi
  done
}

confirm() {
  local prompt="$1"
  read -r -p "${prompt} [y/N]: " answer
  [[ "${answer}" =~ ^[Yy]$ ]]
}

remove_logs() {
  rm -rf "$LOGS_DIR" /tmp/whisper-transcriber.log /tmp/whisper_signal.log
}

remove_models() {
  rm -rf \
    "${MODEL_CACHE_DIR_HF}/models--Systran--faster-whisper-small" \
    "${MODEL_CACHE_DIR_HF}/models--Systran--faster-whisper-medium" \
    "${MODEL_CACHE_DIR_HF}/models--Systran--faster-whisper-tiny" \
    "${MODEL_CACHE_DIR_FW}/small" \
    "${MODEL_CACHE_DIR_FW}/medium" \
    "${MODEL_CACHE_DIR_FW}/tiny"
}

remove_user_data() {
  # Caminhos reais do app (XDG): `wt config path --json`; o fallback é o padrão XDG.
  local data_dir config_dir
  data_dir="${XDG_DATA_HOME:-${HOME}/.local/share}/whisper-transcriber"
  config_dir="${XDG_CONFIG_HOME:-${HOME}/.config}/whisper-transcriber"
  if confirm "Remove history database at ${data_dir}?"; then
    rm -f "${data_dir}/history.sqlite3" "${data_dir}/history.sqlite3-wal" "${data_dir}/history.sqlite3-shm"
  fi
  if confirm "Remove Piper voices at ${data_dir}/voices?"; then
    rm -rf "${data_dir}/voices"
  fi
  if confirm "Remove config and glossary at ${config_dir}?"; then
    rm -rf "${config_dir}"
  fi
}

remove_ydotoold() {
  # Só mexe no serviço se o usuário o criou (unit de usuário chamada ydotoold).
  if command -v systemctl >/dev/null 2>&1 \
    && systemctl --user list-unit-files ydotoold.service >/dev/null 2>&1 \
    && systemctl --user list-unit-files ydotoold.service | grep -q ydotoold; then
    if confirm "Disable the ydotoold user service?"; then
      systemctl --user disable --now ydotoold.service || true
    fi
  fi
}

main() {
  remove_autostart
  stop_daemon
  remove_gnome_shortcut
  remove_ydotoold
  remove_user_data

  if confirm "Remove logs at ${LOGS_DIR}?"; then
    remove_logs
  fi

  if confirm "Remove Whisper model caches?"; then
    remove_models
  fi
}

main "$@"
