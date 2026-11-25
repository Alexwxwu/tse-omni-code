#!/usr/bin/env bash
#
# Create configs/paths.env from the example and sanity-check the environment.
#
#   bash scripts/setup_env.sh
#
set -euo pipefail
REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
TARGET="$REPO_ROOT/configs/paths.env"

if [ -f "$TARGET" ]; then
  echo "[setup_env] $TARGET already exists - leaving it untouched"
else
  cp "$REPO_ROOT/configs/paths.env.example" "$TARGET"
  echo "[setup_env] wrote $TARGET - edit the paths for this machine"
fi

source "$REPO_ROOT/scripts/_env.sh"
echo "[setup_env] TSE_OMNI_ROOT = $TSE_OMNI_ROOT"
echo "[setup_env] DATA_ROOT     = $DATA_ROOT"
echo "[setup_env] ASSET_ROOT    = $ASSET_ROOT"
echo "[setup_env] PYTHON        = $PYTHON"
"$PYTHON" - <<'PY' || true
import importlib
for mod in ("torch", "funcodec", "soundfile", "librosa", "yaml"):
    try:
        m = importlib.import_module(mod)
        print(f"  ok   {mod} {getattr(m, '__version__', '')}")
    except Exception as exc:  # noqa: BLE001
        print(f"  MISS {mod}: {exc}")
PY
