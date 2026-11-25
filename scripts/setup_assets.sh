#!/usr/bin/env bash
#
# Prepare assets/ (FunCodec, pretrained LM, task checkpoints).
#
#   bash scripts/setup_assets.sh --from /path/to/lauraTSE_code_backup
#   bash scripts/setup_assets.sh --download true
#
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_env.sh"

assets_from=
download=false

. "$TSE_OMNI_ROOT/scripts/lib/parse_options.sh"
hf_repo=AlexWu/tseomni

if [ -n "$assets_from" ]; then
  mkdir -p "$ASSET_ROOT/pretrain"
  if [ -d "$assets_from/codec_config" ]; then
    ln -sfn "$assets_from/codec_config" "$ASSET_ROOT/codec_config"
  fi
  if [ -d "$assets_from/checkpoints" ]; then
    ln -sfn "$assets_from/checkpoints" "$ASSET_ROOT/checkpoints"
  fi
  pretrain="$assets_from/model_config/laura_tse_librispeech_dm_e_100.pth"
  if [ -f "$pretrain" ]; then
    ln -sfn "$pretrain" "$ASSET_ROOT/pretrain/laura_tse_librispeech_dm_e_100.pth"
  fi
  echo "[assets] linked from $assets_from"
  ls -l "$ASSET_ROOT"
  exit 0
fi

if [ "$download" == "true" ]; then
  command -v hf >/dev/null 2>&1 || { echo "install huggingface-cli: pip install -U huggingface_hub" >&2; exit 1; }
  mkdir -p "$ASSET_ROOT"
  hf download "$hf_repo" checkpoints --repo-type dataset --local-dir "$ASSET_ROOT/hf_tmp"
  hf download "$hf_repo" codec_config --repo-type dataset --local-dir "$ASSET_ROOT/hf_tmp"
  hf download "$hf_repo" model_config --repo-type dataset --local-dir "$ASSET_ROOT/hf_tmp"
  cp -r "$ASSET_ROOT/hf_tmp"/checkpoints "$ASSET_ROOT/" 2>/dev/null || true
  cp -r "$ASSET_ROOT/hf_tmp"/codec_config "$ASSET_ROOT/" 2>/dev/null || true
  mkdir -p "$ASSET_ROOT/pretrain"
  cp "$ASSET_ROOT/hf_tmp"/model_config/laura_tse_librispeech_dm_e_100.pth "$ASSET_ROOT/pretrain/" 2>/dev/null || true
  echo "[assets] downloaded from $hf_repo"
  exit 0
fi

echo "Nothing to do. Use --from <dir> or --download." >&2
exit 1
