#!/usr/bin/env bash
#
# Unified inference entry for TSE-Omni.
#
#   bash scripts/infer.sh --mode <mode> --mix_wav_scp ... --model_ckpt ...
#
# Modes (scenario -> module -> default model_name):
#   vanilla              audio-only LauraTSE          -> infer.infer
#   vc                   audio / visual cue           -> infer.infer_visual_cue
#   fromvideo            read the video directly      -> infer.infer_visual_cue_from_video
#   streaming_fromvideo  chunked / streaming          -> infer.infer_visual_cue_streaming_from_video
#   switch               target-speaker switch        -> infer.infer_visual_cue_switch_from_video
#   vocc                 visual occlusion             -> infer.infer_visual_cue_vocc_from_video
#   trimodal             audio + visual + transcript  -> infer.infer_trimodal
#   trimodal_gesture     audio + visual + gesture     -> infer.infer_trimodal_gesture
#
# All model names are defined in src/model_registry.py.
#
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_env.sh"

###########
# Setting #
###########

mode=vc

# inputs
mix_wav_scp=
ref_wav_scp=
visual_sync_scp=
text_direc=

# model (LauraTSE LM config + checkpoint)
config_path=${CONFIG:-$TSE_OMNI_ROOT/configs/model/laura_tse.yaml}
model_ckpt=
model_name=                      # registry name; empty = per-mode default

# FunCodec tokenizer
codec_config_file=${CODEC_CONFIG:-$ASSET_ROOT/codec_config/config.yaml}
codec_model_file=${CODEC_MODEL:-$ASSET_ROOT/codec_config/model.pth}

# output
output_dir=                      # default: $OUTPUTS_ROOT/<mode>-<timestamp>

# runtime
num_proc=1
gpus=cuda:0
max_aux_ds=2
enroll_setting=
max_infer_length=
limit_infer_length=True
enroll_stage=both_stage
Laura=1                          # 1 = LauraTSE backbone, 0 = Qwen2 backbone

# switch mode only (csv + mixture directory); defaults come from the environment
switch_csv=${SWITCH_CSV:-}
switch_audio_dir=${SWITCH_AUDIO_DIR:-}

help_message="Usage: bash scripts/infer.sh --mode <mode> --mix_wav_scp ... --ref_wav_scp ... --model_ckpt ...

Modes: vanilla vc fromvideo streaming_fromvideo switch vocc trimodal trimodal_gesture

Common options: --visual_sync_scp --text_direc --config --codec_model_file
                --codec_config_file --output_dir --num_proc --gpus --model_name
                --enroll_setting --enroll_stage --max_infer_length --Laura
See docs/inference.md."

. "$TSE_OMNI_ROOT/scripts/lib/parse_options.sh"

#########################
# Per-mode dispatch     #
#########################
case $mode in
  vanilla)             module=infer.infer;                                 default_model_name=laura_tse ;;
  vc)                  module=infer.infer_visual_cue;                      default_model_name=laura_front_align_omni ;;
  fromvideo)           module=infer.infer_visual_cue_from_video;           default_model_name=laura_front_align_omni ;;
  streaming_fromvideo) module=infer.infer_visual_cue_streaming_from_video; default_model_name=laura_front_align_omni ;;
  switch)              module=infer.infer_visual_cue_switch_from_video;    default_model_name=laura_front_align_switch ;;
  vocc)                module=infer.infer_visual_cue_vocc_from_video;      default_model_name=laura_front_align_omni ;;
  trimodal)            module=infer.infer_trimodal;                        default_model_name=laura_front_align_omni_trimodal ;;
  trimodal_gesture)    module=infer.infer_trimodal_gesture;                default_model_name=laura_front_align_omni_trimodal_gesture ;;
  *)
    echo "Unknown --mode '$mode'." >&2
    echo "Valid: vanilla vc fromvideo streaming_fromvideo switch vocc trimodal trimodal_gesture" >&2
    exit 1
    ;;
esac

[ -z "$model_name" ] && model_name=$default_model_name
[ -z "$output_dir" ] && output_dir="$OUTPUTS_ROOT/${mode}-$(date +%Y%m%d-%H%M%S)"

# per-mode defaults for enrolment / generation length
case $mode in
  vanilla) ;;
  vc|fromvideo|streaming_fromvideo)
    [ -z "$enroll_setting" ]   && enroll_setting=audio_enroll
    [ -z "$max_infer_length" ] && max_infer_length=4 ;;
  switch)
    [ -z "$enroll_setting" ]   && enroll_setting=visual_enroll
    [ -z "$max_infer_length" ] && max_infer_length=6 ;;
  vocc)
    [ -z "$enroll_setting" ]   && enroll_setting=visual_enroll
    [ -z "$max_infer_length" ] && max_infer_length=4 ;;
  trimodal|trimodal_gesture)
    [ -z "$enroll_setting" ]   && enroll_setting=audio_visual_transcript_enroll
    [ -z "$max_infer_length" ] && max_infer_length=4 ;;
esac

required=("$config_path" "$model_ckpt" "$codec_config_file" "$codec_model_file")
if [ "$mode" != "switch" ]; then
  required+=("$mix_wav_scp" "$ref_wav_scp")
fi
for f in "${required[@]}"; do
  if [ ! -f "$f" ]; then
    echo "[infer] required file not found: $f" >&2
    exit 1
  fi
done

mkdir -p "$output_dir"
echo "[infer] mode=$mode model=$model_name"
echo "[infer] ckpt=$model_ckpt"
echo "[infer] out=$output_dir"

common=(--mix_wav_scp "$mix_wav_scp" --ref_wav_scp "$ref_wav_scp"
        --config "$config_path" --model_ckpt "$model_ckpt"
        --num_proc "$num_proc" --gpus $gpus
        --codec_model_file "$codec_model_file" --codec_config_file "$codec_config_file"
        --model_name "$model_name")

case $mode in
  vanilla)
    "$PYTHON" -m "$module" "${common[@]}" --output_dir "$output_dir/wavs" ;;
  trimodal|trimodal_gesture)
    "$PYTHON" -m "$module" "${common[@]}" \
      --visual_sync_scp "$visual_sync_scp" --text_direc "$text_direc" \
      --output_dir "$output_dir/$enroll_setting/wavs" --max_aux_ds "$max_aux_ds" \
      --enroll_setting "$enroll_setting" --max_infer_length "$max_infer_length" \
      --limit_infer_length "$limit_infer_length" --enroll_stage "$enroll_stage" ;;
  vc)
    "$PYTHON" -m "$module" "${common[@]}" \
      --visual_sync_scp "$visual_sync_scp" --output_dir "$output_dir/wavs" \
      --max_aux_ds "$max_aux_ds" \
      --enroll_setting "$enroll_setting" --max_infer_length "$max_infer_length" \
      --limit_infer_length "$limit_infer_length" --enroll_stage "$enroll_stage" --Laura "$Laura" ;;
  switch)
    extra=()
    [ -n "$switch_csv" ] && extra+=(--switch_csv "$switch_csv")
    [ -n "$switch_audio_dir" ] && extra+=(--switch_audio_dir "$switch_audio_dir")
    "$PYTHON" -m "$module" "${common[@]}"       --output_dir "$output_dir/wavs" \
      --max_aux_ds "$max_aux_ds" \
      --enroll_setting "$enroll_setting" --max_infer_length "$max_infer_length" \
      --limit_infer_length "$limit_infer_length" --enroll_stage "$enroll_stage" --Laura "$Laura" "${extra[@]}" ;;
  *)
    "$PYTHON" -m "$module" "${common[@]}" \
      --visual_sync_scp "$visual_sync_scp" --output_dir "$output_dir/wavs" \
      --max_aux_ds "$max_aux_ds" \
      --enroll_setting "$enroll_setting" --max_infer_length "$max_infer_length" \
      --limit_infer_length "$limit_infer_length" --enroll_stage "$enroll_stage" ;;
esac
