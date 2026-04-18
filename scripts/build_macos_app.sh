#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
APP_PATH="$ROOT_DIR/dist/RL Stick Walker.app"
MACOS_SIGN_IDENTITY="${MACOS_SIGN_IDENTITY:-}"

if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "Python executable not found: $PYTHON_BIN" >&2
    exit 1
fi

cd "$ROOT_DIR"
"$PYTHON_BIN" -m PyInstaller --noconfirm --clean RLStickWalker.spec

if [[ -d "$APP_PATH" ]]; then
    xattr -cr "$APP_PATH" || true

    if [[ -n "$MACOS_SIGN_IDENTITY" ]]; then
        codesign --force --deep --sign "$MACOS_SIGN_IDENTITY" --options runtime "$APP_PATH"
        echo
        echo "Re-signed app with identity: $MACOS_SIGN_IDENTITY"
    else
        echo
        echo "Built app uses ad-hoc signing only."
        echo "Gatekeeper may mark it as rejected or show a prohibition badge until you sign it with a real local certificate."
        echo "To sign locally later, run:"
        echo "  MACOS_SIGN_IDENTITY=\"Apple Development: Your Name (...)\" ./scripts/build_macos_app.sh"
    fi
fi

echo
echo "Built app: $APP_PATH"