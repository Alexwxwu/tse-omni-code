#!/usr/bin/env bash
#
# Attention-mass analysis around the target-speaker switch (R1.1).
#
# Teacher-forces the ground-truth tokens, runs one forward pass and records how
# much attention mass goes to the enrolment cue / mixture / generated history.
# Output is JSONL (one record per utterance) + optional attention matrices:
#   SWS_ATTN_DUMP=1 SWS_ATTN_DUMP_DIR=<dir> bash scripts/experiments/attention_probe.sh ...
#
#   bash scripts/experiments/attention_probe.sh --gpu 0 \
#        --mix-scp ... --ref-scp ... --visual-scp ... --ckpt ... --out /tmp/attn.jsonl
#
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../" && pwd)/_env.sh"

gpu=0
mix_scp=
ref_scp=
visual_scp=
ckpt=
config=${CONFIG:-$TSE_OMNI_ROOT/configs/model/laura_tse.yaml}
out=${SWS_ATTN_OUT:-$OUTPUTS_ROOT/attention-$(date +%Y%m%d-%H%M%S)}
codec_dir=${SWITCH_CODEC_DIR:-$DPO_ROOT/funcodec/lrs3_en_switch}
window=30             # teacher-forced frames past the switch
n=0

. "$TSE_OMNI_ROOT/scripts/lib/parse_options.sh"

mkdir -p "$(dirname "$out")"
[ "$out" != "${out%.jsonl}" ] || out="$out/attn.jsonl"

SWS_ATTN=1 SWS_ATTN_OUT="$out" SWS_ATTN_W="$window" \
CUDA_VISIBLE_DEVICES="$gpu" \
  "$PYTHON" -m probes.drift_probe \
    --mix_wav_scp "$mix_scp" --ref_wav_scp "$ref_scp" --visual_sync_scp "$visual_scp" \
    --config "$config" --model_ckpt "$ckpt" \
    --codec_model_file "${CODEC_MODEL:-$ASSET_ROOT/codec_config/model.pth}" \
    --codec_config_file "${CODEC_CONFIG:-$ASSET_ROOT/codec_config/config.yaml}" \
    --model_name laura_front_align_switch --codec_dir "$codec_dir" \
    --sampling 25 --enroll_setting visual_enroll --max_infer_length 6 \
    --limit_infer_length True --enroll_stage ar_stage_only --Laura 1 --gpus "cuda:$gpu" \
    --output_dir "$(dirname "$out")"

echo "[attention_probe] wrote $out"
