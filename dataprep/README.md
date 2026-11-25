# dataprep — lists, codec tokens, visual features

Per-dataset recipes that build the scp lists consumed by `scripts/train.sh` and
`scripts/infer.sh`. All paths come from [`paths.py`](paths.py) (override with
the `LAURA_*` environment variables), so the scripts are machine independent.

```
dataprep/
├── paths.py                  # central path table (edit here or use env vars)
├── scp_utils.py              # scp/csv IO, id construction
├── export_codec.py           # wav scp -> FunCodec tokens (all.scp)
├── check_audio.py            # validate that every wav in a scp exists/is readable
├── check_repeat.py           # detect duplicated utterance ids
├── avhubert_extract/         # AV-HuBERT feature extraction
├── vox2/                     # VoxCeleb2 EN (incl. data_preparation/ mixture simulation)
├── libri/                    # LibriSpeech / Libri2Mix lists
├── lrs3/                     # LRS3 EN
├── ygd/                      # YGD (audio + gesture)
└── librimix/                 # LibriMix (wesep) lists
```

## Pipeline (per dataset)

| step | script pattern | output |
| --- | --- | --- |
| 0 | `vox2/data_preparation/step1_simulate_mixture/` | mixture wavs + `mixture_data_list_*.csv` |
| 1 | `get_<ds>_list.py` | `mix_clean.scp`, `s1.scp` |
| 2 | `get_<ds>_enroll_list.py` | `aux_s1.scp` |
| 3 | `get_<ds>_vocc_list.py` | occlusion variants of the mix list |
| 4 | `export_codec.py` / `replace_path_<ds>_codec.py` | `all.scp` + `*.npy` tokens |
| 5 | `replace_path_<ds>_vsr_feat.py` | VSR-feature scp |
| 6 | `replace_path_<ds>_vsr_vocc_feat.py` | occluded VSR-feature scp |
| 7 | `replace_path_<ds>_vsr_avhubert_continous_feat.py` | AV-HuBERT feature scp |

## Usage

Scripts can be run directly (a small `sys.path` bootstrap is included):

```bash
python dataprep/vox2/get_vox2_list.py --split test_scale --output all
python dataprep/lrs3/replace_path_lrs3_vsr_feat.py --kind test
python dataprep/check_repeat.py --input data/dump/wavs/vox2_en_2spk_test_list-scale/aux_s1.scp
```

Codec tokens (GPU):

```bash
bash scripts/export_codec.sh --scp <s1.scp> --out <dir> --gpus cuda:0,cuda:1
```

AV-HuBERT features:

```bash
python dataprep/avhubert_extract/extract_avhubert.py --help
```

## Environment variables

| variable | default | meaning |
| --- | --- | --- |
| `TSE_OMNI_ROOT` | repo root | base for the default output directory |
| `LAURA_OUTPUT_ROOT` | `$TSE_OMNI_ROOT/data_prepared` | where lists/tokens are written |
| `LAURA_USER_ROOT` | `/mnt/users/hccl.local/wwu` | user data root |
| `LAURA_CORPUS_ROOT` | `/mnt/Corpus-Upload` | shared corpora |
| `LAURA_VSR_LOW_ROOT` | `$LAURA_USER_ROOT/vsr-low` | mixture-simulation outputs |
| `LAURA_YGD_ROOT` | `$LAURA_USER_ROOT/YGD-mix-data/YGD` | YGD corpus |
| `LAURA_AVTSE_ROOT` | `$LAURA_USER_ROOT/AVTSE_Momentum` | long-form LRS3 test set |

Outputs are written under `LAURA_OUTPUT_ROOT` and never into the corpora.
