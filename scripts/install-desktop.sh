#!/usr/bin/env bash
# Install the GNOME desktop launcher (and icon) for this repo into ~/.local/share.
#
# Usage:
#   ./install-desktop.sh [MODEL_DIR] [DRAFT_DIR]
# If MODEL_DIR is given, it is baked into the launcher so clicking the icon works
# without opening a terminal or setting environment variables first.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"
MODEL_DIR="${1:-${MODEL_DIR:-}}"
DRAFT_DIR="${2:-${DRAFT_DIR:-}}"

APPS_DIR="$HOME/.local/share/applications"
ICON_DIR="$HOME/.local/share/icons/hicolor/512x512/apps"
DESKTOP_DEST="$APPS_DIR/start-qwen4-strata.desktop"
ICON_DEST="$ICON_DIR/start-qwen4-strata.png"

mkdir -p "$APPS_DIR" "$ICON_DIR"
install -m 644 "$REPO_DIR/assets/icon.png" "$ICON_DEST"

if [[ -n "$MODEL_DIR" ]]; then
  MODEL_DIR="$(cd -- "$MODEL_DIR" && pwd)"
fi
if [[ -n "$DRAFT_DIR" ]]; then
  DRAFT_DIR="$(cd -- "$DRAFT_DIR" && pwd)"
fi

if command -v ptyxis >/dev/null 2>&1; then
  TERMINAL_CMD="ptyxis --title \"Strata - Qwen4-35B-A3B\" --"
elif command -v gnome-terminal >/dev/null 2>&1; then
  TERMINAL_CMD="gnome-terminal --title=\"Strata - Qwen4-35B-A3B\" --"
elif command -v konsole >/dev/null 2>&1; then
  TERMINAL_CMD="konsole --title \"Strata - Qwen4-35B-A3B\" -e"
else
  TERMINAL_CMD=""
fi

ENV_PREFIX=""
if [[ -n "$MODEL_DIR" ]]; then
  ENV_PREFIX="env MODEL_DIR=$(printf '%q' "$MODEL_DIR")"
  if [[ -n "$DRAFT_DIR" ]]; then
    ENV_PREFIX="$ENV_PREFIX DRAFT_DIR=$(printf '%q' "$DRAFT_DIR")"
  fi
  ENV_PREFIX="$ENV_PREFIX "
fi

cat > "$DESKTOP_DEST" <<EOF
[Desktop Entry]
Type=Application
Version=1.0
Name=Start Qwen4-35B-A3B (Strata)
Name[zh_CN]=启动 Qwen4-35B-A3B (Strata)
Comment=Start the Qwen4-35B-A3B model server on Strata with DFlash2
Comment[zh_CN]=一键启动 Qwen4-35B-A3B 模型服务（Strata + DFlash2）
Exec=$TERMINAL_CMD $ENV_PREFIX$REPO_DIR/scripts/start.sh
Path=$REPO_DIR
Icon=$ICON_DEST
Terminal=false
Categories=Development;
StartupNotify=true
Keywords=Qwen4;Strata;LLM;
EOF

chmod 755 "$DESKTOP_DEST"
if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database "$APPS_DIR" 2>/dev/null || true
fi
echo "Installed launcher: $DESKTOP_DEST"
