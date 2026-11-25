#!/usr/bin/env bash
#
# Unified training entry for TSE-Omni.
#
#   bash scripts/train.sh --mode <mode> [options]
#
# Dataset / scenario is selected with --mode; the model architecture with
# --model_name (see src/model_registry.py).  Every hyper-parameter shown in
# "Settings" below can be overridden on the command line.
#
# Examples:
#   bash scripts/train.sh --mode vox2  --gpu_id 0,1,2,3 --batch_size 32
#   bash scripts/train.sh --mode lrs3_switch --gpu_id 0,1 --exp_name switch_sws
#
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_env.sh"

###########
# Setting #
###########

mode=vox2
model_name=                       # registry name; empty = registry default
data_mode=normal                  # dataset class in src/data/dataload.py
text_direc=

# common hyper-parameters (per-mode defaults are applied below, all overridable)
config_path=${CONFIG:-$TSE_OMNI_ROOT/configs/model/laura_tse.yaml}
continue_from=${PRETRAIN_CKPT:-$ASSET_ROOT/pretrain/laura_tse_librispeech_dm_e_100.pth}
exp_name=                         # run name; default: <mode>-<timestamp>
log_name=                         # full output dir; overrides exp_name
gpu_id=                           # empty -> per-mode default
master_port=                       # empty -> per-mode default
epochs=600
max_length=4
max_enroll_length=2
accu_grad=0
batch_size=                       # empty -> per-mode default
num_workers=                       # empty -> per-mode default (2)
use_tensorboard=0
lr=                               # empty -> per-mode default
use_visual_aux=0
Laura=                             # empty -> per-mode default (1)
lip_setting=                       # empty -> per-mode default (0)
enroll_second=                     # empty -> per-mode default (2)

# data lists (scp; unused by lrs3_switch)
mix_lst_train_path=
aux_train_list=
codec_lst_train_path=
vsr_sync_lst_train_path=
vsr_sync_lst_path=
mix_lst_path=
aux_list=
codec_lst_path=
visual_codec_lst_train_path=${DATA_ROOT}/funcodec/vox2_en/train_avhubert_token/all_visual_code.scp
visual_dir=${VOX2_VIDEO_DIR:-}
vsr_feat_dir=

# switch data (only used by lrs3_switch)
mix_csv_path=${SWITCH_CSV:-}
codec_dir=${SWITCH_CODEC_DIR:-}
switch_audio_dir=${SWITCH_AUDIO_DIR:-}

help_message="Usage: bash scripts/train.sh --mode <mode> [options]

Modes: vox2 vox2_vocc avhubert_vox2 lrs3 lrs3_vocc lrs3_avhubert
       lrs3_switch scale trimodal_vox2 trimodal_ygd ygd

Common options: --model_name --config --continue_from --exp_name --log_name
                --gpu_id --batch_size --lr --epochs --max_length --num_workers
                --enroll_second --lip_setting --text_direc
See docs/training.md."

. "$TSE_OMNI_ROOT/scripts/lib/parse_options.sh"

#########################
# Per-mode dispatch     #
#######################

case $mode in
  vox2)
    mix_lst_train_path=$DATA_ROOT/dump/wavs/vox2_en_2spk_train_list/mix_clean.scp
    aux_train_list=$DATA_ROOT/dump/wavs/vox2_en_2spk_train_list/aux_s1.scp
    codec_lst_train_path=$DATA_ROOT/funcodec/vox2_en/train/all.scp
    vsr_sync_lst_train_path=$DATA_ROOT/funcodec/vox2_en/train_vsr_continous_feat/all_vsr_feat.scp
    vsr_sync_lst_path=$DATA_ROOT/funcodec/vox2_en/train_vsr_continous_feat/test_all_vsr_feat.scp
    mix_lst_path=$DATA_ROOT/dump/wavs/vox2_en_2spk_list/mix_clean.scp
    aux_list=$DATA_ROOT/dump/wavs/vox2_en_2spk_list/aux_s1.scp
    codec_lst_path=$DATA_ROOT/funcodec/vox2_en/test/all.scp
    vsr_feat_dir=$DATA_ROOT/funcodec/vox2_en/train_vsr_continous_feat
    [ -z "$gpu_id" ] && gpu_id='1,3,4,6'; [ -z "$master_port" ] && master_port=1209; [ -z "$batch_size" ] && batch_size=32; [ -z "$lr" ] && lr=1e-3
    model_name=${model_name:-laura_front_align_omni}
    data_mode=normal
    ;;
  vox2_vocc)
    mix_lst_train_path=$DATA_ROOT/dump/wavs/vox2_en_2spk_train_list/mix_clean_vocc.scp
    aux_train_list=$DATA_ROOT/dump/wavs/vox2_en_2spk_train_list/aux_s1.scp
    codec_lst_train_path=$DATA_ROOT/funcodec/vox2_en/train/all.scp
    vsr_sync_lst_train_path=$DATA_ROOT/funcodec/vox2_en/train_vsr_continous_feat/train_all_vsr_feat_vocc.scp
    vsr_sync_lst_path=$DATA_ROOT/funcodec/vox2_en/train_vsr_continous_feat/test_all_vsr_feat_vocc.scp
    mix_lst_path=$DATA_ROOT/dump/wavs/vox2_en_2spk_list/mix_clean_vocc.scp
    aux_list=$DATA_ROOT/dump/wavs/vox2_en_2spk_list/aux_s1.scp
    codec_lst_path=$DATA_ROOT/funcodec/vox2_en/test/all.scp
    vsr_feat_dir='/mnt/users/hccl.local/wwu/Voxceleb2/muse/lip_occ_3type_en/'
    [ -z "$gpu_id" ] && gpu_id='4,5,6,7'; [ -z "$master_port" ] && master_port=1215; [ -z "$batch_size" ] && batch_size=32; [ -z "$lr" ] && lr=1e-3
    model_name=${model_name:-laura_front_align_omni}
    data_mode=vocc_vox2
    ;;
  avhubert_vox2)
    mix_lst_train_path=$DATA_ROOT/dump/wavs/vox2_en_2spk_train_list/mix_clean.scp
    aux_train_list=$DATA_ROOT/dump/wavs/vox2_en_2spk_train_list/aux_s1.scp
    codec_lst_train_path=$DATA_ROOT/funcodec/vox2_en/train/all.scp
    vsr_sync_lst_train_path=$DATA_ROOT/funcodec/vox2_en/train_avhubert_continous_feat/all_vsr_feat.scp
    vsr_sync_lst_path=$DATA_ROOT/funcodec/vox2_en/train_avhubert_continous_feat/test_all_vsr_feat.scp
    mix_lst_path=$DATA_ROOT/dump/wavs/vox2_en_2spk_list/mix_clean.scp
    aux_list=$DATA_ROOT/dump/wavs/vox2_en_2spk_list/aux_s1.scp
    codec_lst_path=$DATA_ROOT/funcodec/vox2_en/test/all.scp
    vsr_feat_dir=$DATA_ROOT/funcodec/vox2_en/train_avhubert_continous_feat
    [ -z "$gpu_id" ] && gpu_id='0,1,2'; [ -z "$master_port" ] && master_port=1117; [ -z "$batch_size" ] && batch_size=20; [ -z "$lr" ] && lr=1e-3
    data_mode=normal
    ;;
  lrs3)
    mix_lst_train_path=$DATA_ROOT/dump/wavs/lrs3_en_2spk_train_list/mix_clean.scp
    aux_train_list=$DATA_ROOT/dump/wavs/lrs3_en_2spk_train_list/aux_s1.scp
    codec_lst_train_path=$DATA_ROOT/funcodec/lrs3_en/train/all.scp
    vsr_sync_lst_train_path=$DATA_ROOT/funcodec/lrs3_en/train_vsr_continous_feat/all_vsr_feat.scp
    vsr_sync_lst_path=$DATA_ROOT/funcodec/lrs3_en/test_vsr_continous_feat/test_all_vsr_feat.scp
    mix_lst_path=$DATA_ROOT/dump/wavs/lrs3_en_2spk_test_list/mix_clean.scp
    aux_list=$DATA_ROOT/dump/wavs/lrs3_en_2spk_test_list/aux_s1.scp
    codec_lst_path=$DATA_ROOT/funcodec/lrs3_en/test/all.scp
    vsr_feat_dir=$DATA_ROOT/funcodec/lrs3_en/train_vsr_continous_feat/
    [ -z "$gpu_id" ] && gpu_id='0,1,2,3'; [ -z "$master_port" ] && master_port=1215; [ -z "$batch_size" ] && batch_size=8; [ -z "$lr" ] && lr=1e-4; [ -z "$Laura" ] && Laura=0
    data_mode=normal
    ;;
  lrs3_vocc)
    mix_lst_train_path=$DATA_ROOT/dump/wavs/lrs3_en_2spk_train_list/mix_clean_vocc.scp
    aux_train_list=$DATA_ROOT/dump/wavs/lrs3_en_2spk_train_list/aux_s1.scp
    codec_lst_train_path=$DATA_ROOT/funcodec/lrs3_en/train/all.scp
    vsr_sync_lst_train_path=$DATA_ROOT/funcodec/lrs3_en/train_vsr_continous_feat/train_all_vsr_feat_vocc.scp
    vsr_sync_lst_path=$DATA_ROOT/funcodec/lrs3_en/test_vsr_continous_feat/test_all_vsr_feat_vocc.scp
    mix_lst_path=$DATA_ROOT/dump/wavs/lrs3_en_2spk_test_list/mix_clean_vocc.scp
    aux_list=$DATA_ROOT/dump/wavs/lrs3_en_2spk_test_list/aux_s1.scp
    codec_lst_path=$DATA_ROOT/funcodec/lrs3_en/test/all.scp
    vsr_feat_dir=$DATA_ROOT/funcodec/lrs3_en/train_vsr_continous_feat
    [ -z "$gpu_id" ] && gpu_id='1,3,4,6'; [ -z "$master_port" ] && master_port=1203; [ -z "$batch_size" ] && batch_size=32; [ -z "$lr" ] && lr=1e-3
    model_name=${model_name:-laura_front_align_omni}
    data_mode=vocc_lrs3
    ;;
  lrs3_avhubert)
    mix_lst_train_path=$DATA_ROOT/dump/wavs/lrs3_en_2spk_train_list/mix_clean.scp
    aux_train_list=$DATA_ROOT/dump/wavs/lrs3_en_2spk_train_list/aux_s1.scp
    codec_lst_train_path=$DATA_ROOT/funcodec/lrs3_en/train/all.scp
    vsr_sync_lst_train_path=$DATA_ROOT/funcodec/lrs3_en/train_avhubert_continous_feat/train_all_vsr_feat.scp
    vsr_sync_lst_path=$DATA_ROOT/funcodec/lrs3_en/test_avhubert_continous_feat/test_all_vsr_feat.scp
    mix_lst_path=$DATA_ROOT/dump/wavs/lrs3_en_2spk_test_list/mix_clean.scp
    aux_list=$DATA_ROOT/dump/wavs/lrs3_en_2spk_test_list/aux_s1.scp
    codec_lst_path=$DATA_ROOT/funcodec/lrs3_en/test/all.scp
    vsr_feat_dir=$DATA_ROOT/funcodec/lrs3_en/train_vsr_continous_feat
    [ -z "$gpu_id" ] && gpu_id='4,5'; [ -z "$master_port" ] && master_port=1207; [ -z "$batch_size" ] && batch_size=32; [ -z "$lr" ] && lr=1e-3
    data_mode=normal
    ;;
  lrs3_switch)
    visual_dir=${LRS3_VIDEO_DIR:-/mnt/Corpus-Upload/lrs3/mp4/}
    [ -z "$mix_csv_path" ] && mix_csv_path=${SWITCH_CSV:-/mnt/users/hccl.local/wwu/switch_memo_testset/mixture_data_list_3mix_switch_6s_lrs3_train_and_test.csv}
    [ -z "$codec_dir" ] && codec_dir=${SWITCH_CODEC_DIR:-$DPO_ROOT/funcodec/lrs3_en_switch}
    [ -z "$switch_audio_dir" ] && switch_audio_dir=${SWITCH_AUDIO_DIR:-/mnt/users/hccl.local/wwu/switch_memo_testset/mixture_switch_long_lrs3/}
    [ -z "$gpu_id" ] && gpu_id='4,5,6,7'; [ -z "$master_port" ] && master_port=1210; [ -z "$batch_size" ] && batch_size=16; [ -z "$lr" ] && lr=1e-3
    [ -z "$max_length" ] && max_length=6; [ -z "$num_workers" ] && num_workers=4; [ -z "$lip_setting" ] && lip_setting=1
    model_name=${model_name:-laura_front_align_switch}
    data_mode=switch
    ;;
  scale)
    mix_lst_train_path=$DATA_ROOT/dump/wavs/vox2_en_2spk_train_list-scale/mix_clean.scp
    aux_train_list=$DATA_ROOT/dump/wavs/vox2_en_2spk_train_list-scale/aux_s1.scp
    codec_lst_train_path=$DATA_ROOT/funcodec/vox2_en/train_scale/all.scp
    vsr_sync_lst_train_path=$DATA_ROOT/funcodec/vox2_en/train_vsr_continous_feat_scale/all_vsr_feat.scp
    vsr_sync_lst_path=$DATA_ROOT/funcodec/vox2_en/train_vsr_continous_feat/test_all_vsr_feat.scp
    mix_lst_path=$DATA_ROOT/dump/wavs/vox2_en_2spk_list/mix_clean.scp
    aux_list=$DATA_ROOT/dump/wavs/vox2_en_2spk_list/aux_s1.scp
    codec_lst_path=$DATA_ROOT/funcodec/vox2_en/test/all.scp
    vsr_feat_dir=$DATA_ROOT/funcodec/vox2_en/train_vsr_continous_feat
    [ -z "$gpu_id" ] && gpu_id='1,4,5,6,7'; [ -z "$master_port" ] && master_port=1203; [ -z "$batch_size" ] && batch_size=20; [ -z "$lr" ] && lr=1e-4
    [ -z "$Laura" ] && Laura=0; [ -z "$lip_setting" ] && lip_setting=1; [ -z "$enroll_second" ] && enroll_second=2
    data_mode=scale
    ;;
  trimodal_vox2)
    mix_lst_train_path=$DATA_ROOT/dump/wavs/vox2_en_2spk_train_list-scale/mix_clean.scp
    aux_train_list=$DATA_ROOT/dump/wavs/vox2_en_2spk_train_list-scale/aux_s1.scp
    codec_lst_train_path=$DATA_ROOT/funcodec/vox2_en/train_scale/all.scp
    vsr_sync_lst_train_path=$DATA_ROOT/funcodec/vox2_en/train_vsr_continous_feat_scale/all_vsr_feat.scp
    vsr_sync_lst_path=$DATA_ROOT/funcodec/vox2_en/train_vsr_continous_feat_scale/test_all_vsr_feat_scale.scp
    mix_lst_path=$DATA_ROOT/dump/wavs/vox2_en_2spk_test_list-scale/mix_clean.scp
    aux_list=$DATA_ROOT/dump/wavs/vox2_en_2spk_test_list-scale/aux_s1.scp
    codec_lst_path=$DATA_ROOT/funcodec/vox2_en/test_scale/all.scp
    vsr_feat_dir=$DATA_ROOT/funcodec/vox2_en/train_vsr_continous_feat
    [ -z "$gpu_id" ] && gpu_id='1'; [ -z "$master_port" ] && master_port=1207; [ -z "$batch_size" ] && batch_size=4; [ -z "$lr" ] && lr=1e-4; [ -z "$num_workers" ] && num_workers=0
    [ -z "$Laura" ] && Laura=1; model_name=${model_name:-laura_front_align_omni_trimodal}
    data_mode=scale_trimodal
    [ -z "$text_direc" ] && text_direc=${VOX2_TEXT_DIR:-/mnt/users/hccl.local/wwu/vsr-low/English/Voxceleb2-En-mix-scale/audio_clean_text_en/}
    ;;
  trimodal_ygd)
    mix_lst_train_path=$DATA_ROOT/dump/wavs/ygd_en_2spk_train_list/mix_clean.scp
    aux_train_list=$DATA_ROOT/dump/wavs/ygd_en_2spk_train_list/aux_s1.scp
    codec_lst_train_path=$DATA_ROOT/funcodec/ygd_en/train/all.scp
    vsr_sync_lst_train_path=$DATA_ROOT/funcodec/ygd_en/train_vsr_continous_feat/train_all_vsr_feat.scp
    vsr_sync_lst_path=$DATA_ROOT/funcodec/ygd_en/test_vsr_continous_feat/test_all_vsr_feat.scp
    mix_lst_path=$DATA_ROOT/dump/wavs/ygd_en_2spk_test_list/mix_clean.scp
    aux_list=$DATA_ROOT/dump/wavs/ygd_en_2spk_test_list/aux_s1.scp
    codec_lst_path=$DATA_ROOT/funcodec/ygd_en/test/all.scp
    vsr_feat_dir=${YGD_GESTURE_DIR:-/mnt/users/hccl.local/wwu/YGD-mix-data/YGD/visual/gesture_embedding/}
    [ -z "$gpu_id" ] && gpu_id='4,5,6,7'; [ -z "$master_port" ] && master_port=1213; [ -z "$batch_size" ] && batch_size=24; [ -z "$lr" ] && lr=1e-4
    [ -z "$Laura" ] && Laura=1; model_name=${model_name:-laura_front_align_omni_trimodal}
    data_mode=scale_trimodal
    [ -z "$text_direc" ] && text_direc=${YGD_TEXT_DIR:-/mnt/users/hccl.local/wwu/YGD-mix-data/YGD/audio_clean_text/}
    ;;
  ygd)
    mix_lst_train_path=$DATA_ROOT/dump/wavs/ygd_en_2spk_train_list/mix_clean.scp
    aux_train_list=$DATA_ROOT/dump/wavs/ygd_en_2spk_train_list/aux_s1.scp
    codec_lst_train_path=$DATA_ROOT/funcodec/ygd_en/train/all.scp
    vsr_sync_lst_train_path=$DATA_ROOT/funcodec/ygd_en/train_vsr_continous_feat/train_all_vsr_feat.scp
    vsr_sync_lst_path=$DATA_ROOT/funcodec/ygd_en/test_vsr_continous_feat/test_all_vsr_feat.scp
    mix_lst_path=$DATA_ROOT/dump/wavs/ygd_en_2spk_test_list/mix_clean.scp
    aux_list=$DATA_ROOT/dump/wavs/ygd_en_2spk_test_list/aux_s1.scp
    codec_lst_path=$DATA_ROOT/funcodec/ygd_en/test/all.scp
    vsr_feat_dir=${YGD_GESTURE_DIR:-/mnt/users/hccl.local/wwu/YGD-mix-data/YGD/visual/gesture_embedding/}
    [ -z "$gpu_id" ] && gpu_id='0'; [ -z "$master_port" ] && master_port=1103; [ -z "$batch_size" ] && batch_size=16; [ -z "$lr" ] && lr=1e-3
    data_mode=normal
    ;;
  *)
    echo "Unknown mode '$mode'. Valid modes: vox2 vox2_vocc avhubert_vox2 lrs3 lrs3_vocc lrs3_avhubert lrs3_switch scale trimodal_vox2 trimodal_ygd ygd"
    exit 1
    ;;
esac

################################
# Launch (torch.distributed.run, 1+ GPUs) #
################################
if [ -z "$log_name" ]; then
  [ -z "$exp_name" ] && exp_name="${mode}-$(date +%Y%m%d-%H%M%S)"
  log_name="$RUNS_ROOT/$exp_name"
fi
# global fallbacks for anything a mode did not set
gpu_id=${gpu_id:-0}
master_port=${master_port:-1209}
batch_size=${batch_size:-8}
lr=${lr:-1e-3}
num_workers=${num_workers:-2}
Laura=${Laura:-1}
lip_setting=${lip_setting:-0}
enroll_second=${enroll_second:-2}

mkdir -p "$log_name"

if [ ! -f "$config_path" ]; then
  echo "[train] model config not found: $config_path" >&2
  exit 1
fi
if [ "$continue_from" != "false" ] && [ -n "$continue_from" ] && [ ! -f "$continue_from" ]; then
  echo "[train] --continue_from not found: $continue_from" >&2
  exit 1
fi

echo "[train] mode=$mode model=${model_name:-<registry default>} log=$log_name"
echo "[train] config=$config_path"
echo "[train] continue_from=${continue_from:-<random init>}"

# Fail early with a readable message if the lists for this mode are missing.
missing=()
if [ "$mode" == "lrs3_switch" ]; then
  [ -f "$mix_csv_path" ] || missing+=("$mix_csv_path")
  [ -d "$switch_audio_dir" ] || missing+=("$switch_audio_dir")
else
  for f in "$mix_lst_train_path" "$aux_train_list" "$codec_lst_train_path" \
           "$vsr_sync_lst_train_path" "$vsr_sync_lst_path" \
           "$mix_lst_path" "$aux_list" "$codec_lst_path"; do
    [ -f "$f" ] || missing+=("$f")
  done
fi
if [ ${#missing[@]} -gt 0 ]; then
  echo "[train] missing data for --mode $mode:" >&2
  printf '  %s\n' "${missing[@]}" >&2
  echo "[train] prepare the lists with dataprep/ (see docs/data.md) and point" >&2
  echo "        DATA_ROOT at the directory that contains dump/ and funcodec/." >&2
  exit 1
fi

num_gpus=$(echo "$gpu_id" | awk -F ',' '{print NF}')

extra_args=()
[ -n "$model_name" ] && extra_args+=(--model_name "$model_name")

if [ "$mode" == "lrs3_switch" ]; then
  extra_args+=(--mix_csv_path "$mix_csv_path" --codec_dir "$codec_dir"
               --visual_dir "$visual_dir" --switch_audio_dir "$switch_audio_dir")
else
  extra_args+=(--mix_lst_train_path "$mix_lst_train_path"
               --aux_train_list "$aux_train_list"
               --codec_lst_train_path "$codec_lst_train_path"
               --vsr_sync_lst_train_path "$vsr_sync_lst_train_path"
               --vsr_sync_lst_path "$vsr_sync_lst_path"
               --mix_lst_path "$mix_lst_path"
               --aux_list "$aux_list"
               --codec_lst_path "$codec_lst_path"
               --visual_codec_lst_train_path "$visual_codec_lst_train_path"
               --visual_dir "$visual_dir"
               --vsr_feat_dir "$vsr_feat_dir")
fi

touch "$log_name/train.log"
CUDA_VISIBLE_DEVICES="$gpu_id" \
"$PYTHON" -m torch.distributed.run --nproc_per_node="$num_gpus" --master_port="$master_port" \
  -m train.main \
  --log_name "$log_name" \
  --config "$config_path" \
  --epochs "$epochs" \
  --max_length "$max_length" \
  --max_enroll_length "$max_enroll_length" \
  --accu_grad "$accu_grad" \
  --batch_size "$batch_size" \
  --num_workers "$num_workers" \
  --use_tensorboard "$use_tensorboard" \
  --lr "$lr" \
  --use_visual_aux "$use_visual_aux" \
  --Laura "$Laura" \
  --lip_setting "$lip_setting" \
  --enroll_second "$enroll_second" \
  --continue_from "${continue_from:-false}" \
  --data_mode "$data_mode" \
  --text_direc "$text_direc" \
  "${extra_args[@]}" \
  2>&1 | tee -a "$log_name/train.log"
