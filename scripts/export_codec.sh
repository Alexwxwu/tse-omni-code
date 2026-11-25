#!/usr/bin/env bash
# Encode a wav scp into FunCodec tokens used by training.
#
#   bash scripts/export_codec.sh --scp data/dump/wavs/vox2_en_2spk_train_list/s1.scp \
#        --out data_prepared/funcodec/vox2_en/train --gpus cuda:0,cuda:1
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_env.sh"

scp=
out=
gpus=cuda:0
num_proc=1
normalize=false

. "$TSE_OMNI_ROOT/scripts/lib/parse_options.sh"

codec_config=${CODEC_CONFIG:-$ASSET_ROOT/codec_config/config.yaml}
codec_model=${CODEC_MODEL:-$ASSET_ROOT/codec_config/model.pth}

if [ ! -f "$scp" ]; then echo "[export_codec] --scp not found: $scp" >&2; exit 1; fi

gpu_list=$(echo "$gpus" | tr ',' ' ')
num_proc=$(echo "$gpus" | awk -F ',' '{print NF}')

extra=()
[ "$normalize" == "true" ] && extra+=(--normalize)

"$PYTHON" "$TSE_OMNI_ROOT/dataprep/export_codec.py" \
  --scp-file "$scp" --output "${out:-$DATA_ROOT/funcodec/encoded}" \
  --config "$codec_config" --model "$codec_model" \
  --num-proc "$num_proc" --gpus $gpu_list "${extra[@]}"
