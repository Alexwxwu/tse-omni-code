# evaluation

Objective metrics for generated target speech. The runner dispatches the
scripts in `src/eval/` and aggregates their numbers.

```bash
bash scripts/evaluate.sh \
  --wav-dir outputs/switch-demo/wavs \
  --ref-dir /path/to/clean/s1 \
  --ref-text /path/to/transcripts.txt \
  --out-dir outputs/switch-demo/eval \
  --metrics dnsmos,wer,wavlm,wespeaker --gpus cuda:0 --num_proc 1
```

| metric | dependency | output |
| --- | --- | --- |
| `dnsmos` | DNS-Challenge DNSMOS | `dnsmos.csv`, `dnsmos.log` |
| `nisqa` | NISQA repo | `nisqa.csv` |
| `wer` | openai-whisper + jiwer | `whisper_transcripts.txt`, `wer.txt`, `wer.csv` |
| `speechbert` | DiscreteSpeechMetrics | `speech_bert_results.csv` |
| `wavlm` | `microsoft/wavlm-base-plus-sv` | `wavlm_base_plus_sv_spksim.csv` |
| `wespeaker` | wespeaker | `wespeaker_sim.csv` |

The aggregate is written to `summary.json` and `summary.md`; the full stdout of
every metric is in `run.log`.

See [`../docs/evaluation.md`](../docs/evaluation.md) for prerequisites, the
output schema and offline-cluster notes.
