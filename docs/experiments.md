# Experiment probes

The probes reuse the inference stack (`src/bin/tse_inference_visual.py`) and
monkey-patch one model method, so they always measure the *same* checkpoint
used for generation. All of them are driven by environment variables and live
in `src/probes/`.

## 1. Target-speaker switch (`scripts/experiments/drift_probe.sh`)

Re-runs the switch test set with a controlled visual cue after the switch:

| `--cond` | post-switch visual | enrolment prefix |
| --- | --- | --- |
| `async` | zeroed 3 frames after switch | clean |
| `sync` | kept for the whole utterance | clean |
| `weak` | zeroed 3 frames after switch | first 1.5 s zeroed |
| `mism` | zeroed 3 frames after switch | replaced by the interferer's lips |

```bash
bash scripts/experiments/drift_probe.sh --cond async --gpu 0 \
  --mix-scp  data_dpo/dump/wavs/lrs3_en_2spk_test_list/mix_clean.scp \
  --ref-scp  data_dpo/dump/wavs/lrs3_en_2spk_test_list/aux_s1.scp \
  --visual-scp data_dpo/funcodec/lrs3_en/test_vsr_continous_feat/test_all_vsr_feat.scp \
  --ckpt assets/checkpoints/switch/switch_add_token_from_omni/model_dict_best.pt
```

Outputs: `<out>/wavs/*.wav` and `<out>/tokens.jsonl` (generated token ids per
utterance). Useful env knobs (`src/probes/drift_probe.py`):

| env | default | meaning |
| --- | --- | --- |
| `SWS_PROBE_CLEAN` | 0 | `1` keeps the visual cue after the switch |
| `SWS_PROBE_CUE_FRAMES` | 3 | frames of cue kept after the switch |
| `SWS_PROBE_PREFIX_ZERO_SEC` | 0 | zero the first N seconds of the enrolment |
| `SWS_PROBE_PREFIX_SWAP` | 0 | replace the enrolment prefix by the other speaker |
| `SWS_PROBE_NOSWITCH` | 0 | keep the first speaker's lips throughout |
| `SWS_PROBE_NOSYNTH` | 1 | skip waveform synthesis (faster token-only runs) |
| `SWS_PROBE_FORCE_LEN` | 0 | ban EOS, decode exactly the mixture length |
| `SWS_PROBE_OUT` | `/tmp/sws_probe.jsonl` | token dump |

## 2. Attention mass around the switch (`scripts/experiments/attention_probe.sh`)

Teacher-forces the ground-truth tokens up to `k + W` frames around the switch,
runs one forward pass and records the self-attention mass on four prompt
groups and the generated history:

```
cue  = enrolment visual tokens
sep  = separator embedding
mix  = mixture audio tokens
task = task-id embedding
hist = previously generated codec tokens (visual already fused)
```

```bash
bash scripts/experiments/attention_probe.sh --gpu 0 \
  --mix-scp ... --ref-scp ... --visual-scp ... \
  --ckpt assets/checkpoints/switch/switch_add_token_from_omni/model_dict_best.pt \
  --out outputs/attn/attn.jsonl --window 30
```

Each JSONL record: `{stem, k, L, T, va, mix, n_hist, layers: [[{cue,sep,mix,task,hist,r}]]}`
where `r` is the query position relative to the switch frame. Set
`SWS_ATTN_DUMP=1 SWS_ATTN_DUMP_DIR=<dir>` to also save the last two layers'
attention matrices as `*.npz`.

Because the probe replaces `decode_codec_visual_cue`, the wav written during
an attention run is a dummy — use the JSONL, not the audio.

## 3. Visual ablation

The same drift entry covers the "how much does the model still look at the
cue" ablations:

| question | how |
| --- | --- |
| history vs. visual inside history | `SWS_ATTN_NOVIS=1` with the attention probe (zeroes `visual_sync_encode`) |
| cue-only model | `--cond sync` |
| no post-switch cue | `--cond async` |
| weak cue | `--cond weak` |
| ambiguous cue | `--cond mism` |

## 4. Probability / teacher-forcing probes

`src/probes/sws_prob.py` and `src/probes/sws_tf.py` hook the model to dump
per-step token probabilities and teacher-forced targets. Enable them with
`SWS_PROBE_PROB=1` / `SWS_PROBE_TF=1` when calling `probes.drift_probe`.
