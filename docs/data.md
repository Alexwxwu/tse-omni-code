# Data

This page describes the on-disk data layout, the scp formats, and how to build
a new corpus from wavs/videos.

## 1. Directory layout

```
data/                      # evaluation / training lists shipped with the repo
├── dump/wavs/
│   ├── vox2_en_2spk_train_list/{mix_clean,s1,aux_s1}.scp
│   ├── vox2_en_2spk_test_list-scale/{mix_clean,s1,aux_s1}.scp
│   ├── lrs3_en_2spk_{train,test}_list/...
│   └── ygd_en_2spk_{train,test}_list/...
└── funcodec/
    ├── vox2_en/{train,test,train_scale,test_scale}/all.scp
    ├── vox2_en/train_vsr_continous_feat/all_vsr_feat.scp
    ├── lrs3_en/{train,test}/all.scp
    └── lrs3_en/{train,test}_vsr_continous_feat/*.scp

data_dpo/                  # switch / dpo specific lists and tokens
├── dump/wavs/lrs3_en_2spk_test_list/...
└── funcodec/lrs3_en_switch/test/*.npy
```

`data/` and `data_dpo/` only contain **lists and token files**; the wavs and
videos stay in the corpora (`/mnt/Corpus-Upload`, `vsr-low`, ...) and are
referenced by absolute paths inside the scp files.

## 2. scp formats

All lists are plain text, space separated:

| file | format | meaning |
| --- | --- | --- |
| `mix_clean.scp` | `<utt_id> <wav>` | 2-speaker mixture |
| `s1.scp` | `<utt_id> <wav>` | clean target (used to encode target tokens) |
| `aux_s1.scp` | `<utt_id> <wav>` | enrolment utterance of the target speaker |
| `all.scp` | `<utt_id> <npy>` | FunCodec tokens, `[T, 32]` int16 |
| `*_vsr_feat.scp` | `<utt_id> <npy>` | 512-d visual front-end features, 25 Hz |

`utt_id` is shared by every list of one utterance; inference output names are
derived from it (`<utt_id>.wav`, plus a condition suffix for probes).

## 3. Preprocessing pipeline

```
raw corpus ──► mixture simulation ──► mix_clean/s1/aux_s1.scp
                                        │
                    ┌───────────────────┼────────────────────┐
                    ▼                   ▼                    ▼
            FunCodec tokens       VSR features         AV-HuBERT features
            (all.scp)             (*_vsr_feat.scp)     (*_avhubert*.scp)
```

1. **Mixture simulation**. The VoxCeleb2 recipe used for the paper is kept in
   `dataprep/vox2/data_preparation/step1_simulate_mixture/`; it produces a
   `mixture_data_list_*.csv` with the `mix / s1 / s2` entries and the wavs.
   Other corpora use their own simulator but must produce the same csv/scp
   fields.
2. **List generation** — `dataprep/vox2|/lrs3|/ygd|/librimix/get_*_list.py`.
   Writes `mix_clean.scp`, `s1.scp` and `aux_s1.scp` under
   `$LAURA_OUTPUT_ROOT/dump/wavs/<dataset>_<...>_list/`.
3. **FunCodec tokens** — `scripts/export_codec.sh` (or
   `dataprep/export_codec.py` directly) encodes `s1.scp` into `.npy` and
   writes `all.scp`.
4. **Visual features** — `dataprep/*/replace_path_*_vsr_feat.py` maps the
   token scp to pre-extracted VSR / AV-HuBERT feature files.

Every script reads paths from `dataprep/paths.py`, which in turn honours the
`LAURA_*` environment variables (see `configs/paths.env.example`), so moving to
another machine only requires editing env vars, not the scripts.

## 4. Examples

VoxCeleb2 (audio+visual):

```bash
export PYTHONPATH=$PWD/dataprep
python dataprep/vox2/get_vox2_list.py        --split train_scale --output all
python dataprep/vox2/get_vox2_enroll_list.py --split train_scale
python dataprep/vox2/replace_path_vox2_vsr_feat.py
```

LRS3 switch (missing-cue robustness):

```bash
python dataprep/lrs3/get_lrs3_list.py --split test
python dataprep/lrs3/replace_path_lrs3_vsr_feat.py --kind test
```

Codec tokens:

```bash
bash scripts/export_codec.sh \
  --scp data/dump/wavs/vox2_en_2spk_train_list/s1.scp \
  --out data_prepared/funcodec/vox2_en/train \
  --gpus cuda:0,cuda:1,cuda:2,cuda:3
```

## 5. Sanity checks

```bash
python dataprep/check_audio.py  --scp data/dump/wavs/vox2_en_2spk_test_list-scale/mix_clean.scp
python dataprep/check_repeat.py --input data/dump/wavs/vox2_en_2spk_test_list-scale/aux_s1.scp
```

`train.sh` reads one scp per role (`--mix_lst_train_path`,
`--codec_lst_train_path`, `--vsr_sync_lst_train_path`, ...); if a list is
missing the training run stops immediately with the path printed.
