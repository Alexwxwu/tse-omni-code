#!/usr/bin/env bash
#
# Repository self-check: python syntax, imports, unit tests, CLI entry points.
#
#   bash scripts/verify.sh [--full]
#
# --full additionally runs a 2-utterance inference smoke test when the
# shipped data lists and a checkpoint are available.
#
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_env.sh"
. "$TSE_OMNI_ROOT/scripts/lib/parse_options.sh"

full=false

echo "[verify] python: $($PYTHON -V 2>&1)"
echo "[verify] compiling..."
"$PYTHON" -m compileall -q "$TSE_OMNI_ROOT/src" "$TSE_OMNI_ROOT/dataprep" \
  "$TSE_OMNI_ROOT/evaluation" "$TSE_OMNI_ROOT/tests"

echo "[verify] unit tests..."
cd "$TSE_OMNI_ROOT"
PYTHONPATH="$TSE_OMNI_ROOT/src" "$PYTHON" -m unittest discover -s tests -v

echo "[verify] entry points..."
PYTHONPATH="$TSE_OMNI_ROOT/src" "$PYTHON" -m train.main --help >/dev/null
for m in infer.infer infer.infer_visual_cue infer.infer_visual_cue_switch_from_video \
         infer.infer_trimodal eval.dnsmos eval.wer; do
  PYTHONPATH="$TSE_OMNI_ROOT/src" "$PYTHON" -m "$m" --help >/dev/null
done

if [ "$full" == "true" ]; then
  ckpt="$ASSET_ROOT/pretrain/laura_tse_librispeech_dm_e_100.pth"
  mix="$DATA_ROOT/dump/wavs/vox2_en_2spk_test_list-scale/mix_clean.scp"
  ref="$DATA_ROOT/dump/wavs/vox2_en_2spk_test_list-scale/aux_s1.scp"
  if [ -f "$ckpt" ] && [ -f "$mix" ]; then
    tmp=$(mktemp -d)
    head -2 "$mix" > "$tmp/mix.scp"
    head -2 "$ref" > "$tmp/aux.scp"
    PYTHON="$PYTHON" bash "$TSE_OMNI_ROOT/scripts/infer.sh" --mode vanilla \
      --mix_wav_scp "$tmp/mix.scp" --ref_wav_scp "$tmp/aux.scp" \
      --model_ckpt "$ckpt" --output_dir "$tmp/out" --num_proc 1 --gpus cuda:0
    ls "$tmp/out/wavs"/*.wav >/dev/null
    echo "[verify] inference OK ($(ls "$tmp/out/wavs" | wc -l) wavs)"
  else
    echo "[verify] skip inference smoke test (checkpoint or lists missing)"
  fi
fi

echo "[verify] all checks passed"
