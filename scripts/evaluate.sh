#!/usr/bin/env bash
# Evaluate a directory of generated wavs with the TSE-Omni metrics.
#
#   bash scripts/evaluate.sh --wav-dir outputs/xxx/wavs \
#        --ref-dir /path/to/clean_s1 --ref-text /path/to/transcripts.txt \
#        --out-dir outputs/xxx/eval
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_env.sh"

wav_dir=
ref_dir=
ref_text=
out_dir=
metrics=dnsmos,wer,wavlm,wespeaker
gpus=cuda:0
num_proc=1
limit=0

help_message="Usage: bash scripts/evaluate.sh --wav-dir <dir> [--ref-dir <dir>] [--ref-text <txt>] [--out-dir <dir>]

Options: --metrics dnsmos,wer,wavlm,wespeaker,speechbert,nisqa
         --gpus --num_proc --limit --whisper-model
See docs/evaluation.md."

. "$TSE_OMNI_ROOT/scripts/lib/parse_options.sh"

"$PYTHON" "$TSE_OMNI_ROOT/evaluation/run_eval.py" \
  --wav-dir "$wav_dir" \
  ${ref_dir:+--ref-dir "$ref_dir"} \
  ${ref_text:+--ref-text "$ref_text"} \
  --out-dir "${out_dir:-$(dirname "$wav_dir")/eval}" \
  --metrics "$metrics" \
  --gpus $gpus --num-proc "$num_proc" --limit "$limit"
