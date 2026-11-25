#!/usr/bin/env bash
#
# Extract AV-HuBERT discrete tokens + continuous features for a wav scp.
#
#   bash dataprep/avhubert_extract/run_extract.sh \
#        --scp data/dump/wavs/vox2_en_2spk_train_list/mix_clean.scp \
#        --partition train --gpu 0
#
# Outputs (one .npy per utterance, mirroring the video sub-path):
#   <out-root>/standalone_avhubert_token/<partition>/<spk>/<vid>/<utt>.npy
#   <out-root>/standalone_avhubert_continous_feat/<partition>/<spk>/<vid>/<utt>.npy
#
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/scripts/_env.sh"
. "$TSE_OMNI_ROOT/scripts/lib/parse_options.sh"

scp=${SCP:-$DPO_ROOT/dump/wavs/vox2_en_2spk_train_list/mix_clean.scp}
visual_dir=${VOX2_VIDEO_DIR:-/mnt/users/hccl.local/wwu/Voxceleb2/origin/video/}
audio_dir=${VOX2_AUDIO_DIR:-/mnt/users/hccl.local/wwu/Voxceleb2/muse/audio_clean/}
partition=train
out_root=${AVHUBERT_OUT:-$DATA_ROOT/funcodec/vox2_en}
gpu=0
modalities=video
extra=()

av2unit_path=${AV2UNIT_CKPT:-/mnt/users/hccl.local/wwu/av2av/mavhubert_large_noise.pt}
avhubert_path=${AVHUBERT_CKPT:-/mnt/users/hccl.local/wwu/lauraTSE_code_refact/large_vox_iter5.pt}
fairseq_path=${FAIRSEQ_PATH:-/mnt/users/hccl.local/wwu/av2av/fairseq}

[ -f "$scp" ] || { echo "[avhubert] --scp not found: $scp" >&2; exit 1; }

CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" "$(dirname "${BASH_SOURCE[0]}")/extract_avhubert.py" \
  --scp "$scp" \
  --visual-dir "$visual_dir" \
  --audio-dir "$audio_dir" \
  --partition "$partition" \
  --token-save-dir "$out_root/standalone_avhubert_token" \
  --emb-save-dir "$out_root/standalone_avhubert_continous_feat" \
  --av2unit-path "$av2unit_path" \
  --avhubertvanilla-path "$avhubert_path" \
  --fairseq-path "$fairseq_path" \
  --modalities "$modalities" "${extra[@]}"
