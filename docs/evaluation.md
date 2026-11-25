# Evaluation

`evaluation/run_eval.py` runs the objective metrics on a directory of generated
wavs and aggregates the numbers into `summary.json` / `summary.md`. The metric
implementations live in `src/eval/` and are independent scripts, so each one
can also be run directly.

## 1. Metrics

| metric | script | measures |
| --- | --- | --- |
| `dnsmos` | `eval.dnsmos` | P.835 SIG / BAK / OVRL (DNSMOS ONNX) |
| `nisqa` | `eval.nisqa` | NISQA MOS (external repository, CLI) |
| `wer` | `eval.wer` | Whisper transcription + jiwer WER |
| `speechbert` | `eval.speech_bert` | SpeechBERTScore precision (DiscreteSpeechMetrics) |
| `wavlm` | `eval.wavlm_base_plus_sv_spksim_eval` | WavLM base+ speaker-similarity |
| `wespeaker` | `eval.wespeaker_eval` | WeSpeaker cosine similarity |

## 2. Prerequisites

* Generated wavs in one flat folder (`<wav-dir>/*.wav`).
* Clean reference wavs in one folder, same base names (`<ref-dir>`); probe
  suffixes (`_mask...`, `_switch...`) are stripped before matching.
* For WER: a transcript file `name.wav| text` (one line per utterance) and the
  `whisper` package (model `base` by default).
* For DNSMOS: `DNS-Challenge/DNSMOS` with `pDNSMOS/*.onnx` and `model_v8.onnx`
  (`DNSMOS_DIR`).
* For NISQA: a checkout of `gabrielmittag/NISQA` (`NISQA_DIR`).
* For SpeechBERT: `DiscreteSpeechMetrics` on `PYTHONPATH`
  (`DISCRETE_SPEECH_METRICS`).

Metrics whose packages are missing are skipped with a message instead of
failing the whole run.

## 3. Usage

```bash
bash scripts/evaluate.sh \
  --wav-dir outputs/switch-demo/wavs \
  --ref-dir /path/to/clean/s1 \
  --ref-text /path/to/transcripts.txt \
  --out-dir outputs/switch-demo/eval \
  --metrics dnsmos,wer,wavlm,wespeaker,wespeaker \
  --gpus cuda:0 --num_proc 1
```

Or directly:

```bash
PYTHONPATH=src python evaluation/run_eval.py --wav-dir ... --ref-dir ... \
  --ref-text ... --out-dir ... --metrics dnsmos,wer
```

A single metric:

```bash
PYTHONPATH=src python -m eval.wer -t <wav-dir> -r <transcripts.txt> \
  -o <out>/whisper_transcripts.txt -m base --num_proc 4 --gpus cuda:0
```

## 4. Outputs

```
<out-dir>/
├── summary.json          # {"metrics_run": [...], "scores": {...}}
├── summary.md            # markdown table
├── run.log               # full stdout/stderr of every metric
├── dnsmos.csv / dnsmos.log
├── wer.txt / wer.csv
├── speech_bert.txt / speech_bert_results.csv
├── wavlm_base_plus_sv_spksim.{txt,csv}
└── wespeaker_sim.{log,csv}
```

`summary.json` keys: `dnsmos_sig`, `dnsmos_bak`, `dnsmos_ovrl`, `nisqa`,
`wer`, `speechbert`, `wavlm_sim`, `wespeaker_sim`.

## 5. Notes

* `--limit N` evaluates only the first N utterances for the similarity metrics
  (`wavlm`, `speechbert`, `nisqa`); useful for smoke tests.
* Similarity metrics crop the pair to the shorter waveform and zero-pad very
  short clips (< 1 s) to keep the WavLM front-end stable.
* `wavlm` (and Whisper) download their weights from Hugging Face on first use.
  On an offline cluster set `WAVLM_MODEL=/path/to/local/wavlm-base-plus-sv` and
  pre-populate the Whisper cache (`~/.cache/whisper`), or pre-download once on a
  machine with network access.
* The WER reference file can be produced from any ASR/GT transcripts; the
  Whisper output is written next to it as `<out>/whisper_transcripts.txt` and
  can be inspected/reused.
