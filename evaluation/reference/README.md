# reference transcripts

`libri2mix_whisper_base.txt` — Whisper-base transcripts of the Libri2Mix clean
test set, in the `name.wav| sentence` format consumed by the WER metric:

```bash
PYTHONPATH=src python -m eval.wer -t <wav-dir> -r evaluation/reference/libri2mix_whisper_base.txt \
  -o <out>/whisper_transcripts.txt -m base
```

For other test sets, generate a transcript file with the same format from the
ground-truth text (or from a strong ASR on the clean references).
