#!/usr/bin/env bash
#
# Probe what the model relies on *after* a target-speaker switch (R3.4 / R1.2).
#
# The four conditions control the visual cue after the switch point:
#   async : visual zeroed 3 frames after the switch (model must use its own predictions)
#   sync  : visual kept for the whole utterance (cue is always available)
#   weak  : async + first 1.5 s of the enrolment prefix zeroed (0.5 s cue left)
#   mism  : async + enrolment prefix taken from the interfering speaker
#
#   bash scripts/experiments/drift_probe.sh --cond async --gpu 0 \
#        --mix-scp ... --ref-scp ... --visual-scp ... --ckpt ...
#
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../" && pwd)/_env.sh"

cond=async
gpu=0
mix_scp=
ref_scp=
visual_scp=
ckpt=
config=${CONFIG:-$TSE_OMNI_ROOT/configs/model/laura_tse.yaml}
out_dir=
codec_dir=${SWITCH_CODEC_DIR:-$DPO_ROOT/funcodec/lrs3_en_switch}
n=0                   # 0 = all utterances
max_len=6

. "$TSE_OMNI_ROOT/scripts/lib/parse_options.sh"

extra_env=()
case $cond in
  async) extra_env+=(SWS_PROBE_CLEAN=0) ;;
  sync)  extra_env+=(SWS_PROBE_CLEAN=1) ;;
  weak)  extra_env+=(SWS_PROBE_CLEAN=0 SWS_PROBE_PREFIX_ZERO_SEC=1.5) ;;
  mism)  extra_env+=(SWS_PROBE_CLEAN=0 SWS_PROBE_PREFIX_SWAP=1 SWS_PROBE_PREFIX_SWAP_SEC=2) ;;
  *) echo "unknown --cond '$cond' (async|sync|weak|mism)" >&2; exit 1 ;;
esac

[ -z "$out_dir" ] && out_dir="$OUTPUTS_ROOT/drift-$cond-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$out_dir"

env CUDA_VISIBLE_DEVICES="$gpu" \
    SWS_PROBE_N="$n" SWS_PROBE_NOSYNTH=0 SWS_PROBE_INT=none \
    SWS_PROBE_TAG="$cond" SWS_PROBE_OUT="$out_dir/tokens.jsonl" \
    "${extra_env[@]}" \
  "$PYTHON" -m probes.drift_probe \
    --mix_wav_scp "$mix_scp" --ref_wav_scp "$ref_scp" --visual_sync_scp "$visual_scp" \
    --config "$config" --model_ckpt "$ckpt" \
    --codec_model_file "${CODEC_MODEL:-$ASSET_ROOT/codec_config/model.pth}" \
    --codec_config_file "${CODEC_CONFIG:-$ASSET_ROOT/codec_config/config.yaml}" \
    --model_name laura_front_align_switch --codec_dir "$codec_dir" \
    --sampling 25 --enroll_setting visual_enroll --max_infer_length "$max_len" \
    --limit_infer_length True --enroll_stage ar_stage_only --Laura 1 --gpus "cuda:$gpu" \
    --output_dir "$out_dir"

echo "[drift_probe] outputs in $out_dir"
