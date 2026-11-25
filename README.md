# TSE-Omni

**A single auto-regressive LLM for multi-cue target speaker extraction (TSE).**

TSE-Omni reformulates target speaker extraction as next-token prediction: a
decoder-only language model consumes a *mixture* plus an *enrolment cue*
(audio, lip video, transcript, or a combination) and generates the target
speaker's FunCodec semantic tokens, which are decoded back to a waveform. The
same model handles audio-only, visual, trimodal, occlusion, streaming and
target-speaker-switch conditions; predicted history acts as a self-enrolment
cue, which is what makes the switch scenario work.

This repository is a cleaned, self-contained version of the research code used
for the TSE-Omni experiments. It contains **data preprocessing, data loading,
training, inference, experiment probes and evaluation**, with one entry point
per stage and no hard-coded user paths.

---

## 1. Repository layout

```
.
├── configs/
│   ├── model/laura_tse.yaml       # model + training config (FunCodec format)
│   └── paths.env.example          # per-machine overrides -> copy to paths.env
├── src/
│   ├── model_registry.py          # --model_name -> python class (single source of truth)
│   ├── _funcodec.py               # build_model(): config -> model
│   ├── _funcodec_data/            # FunCodec iterators used by the trainer
│   ├── models/                    # LauraTSE / Qwen2 model definitions
│   ├── data/dataload.py           # all dataset classes + get_dataloader()
│   ├── train/                     # main.py, solver.py, solver_dpo.py
│   ├── infer/                     # one entry per inference scenario
│   ├── bin/                       # TSExtraction: load model + decode tokens -> wav
│   ├── probes/                    # attention / drift / probability probes
│   ├── eval/                      # DNSMOS, WER, SpeechBERT, WavLM, WeSpeaker, NISQA
│   └── utils/                     # mel front-end, IO, misc
├── dataprep/                      # mixture simulation, scp / codec / VSR-feature recipes
├── scripts/
│   ├── train.sh                   # single training entry (--mode ...)
│   ├── infer.sh                   # single inference entry (--mode ...)
│   ├── evaluate.sh                # metric runner
│   ├── export_codec.sh            # wav -> FunCodec tokens
│   ├── setup_assets.sh            # link/download checkpoints + codec
│   └── experiments/               # attention probe, switch drift probe
├── evaluation/run_eval.py         # dispatches src/eval/*, writes summary.json
├── docs/                          # data, training, inference, evaluation, experiments
└── tests/                         # import / registry / config smoke tests
```

## 2. Installation

Experiments are run with Python 3.9-3.10 and a CUDA build of PyTorch.

```bash
conda create -n FAcodec python=3.9
conda activate FAcodec
pip install -r requirements.txt
```

FunCodec is the audio tokenizer and is a hard dependency:

```bash
git clone https://github.com/modelscope/FunCodec
cd FunCodec && pip install -e .          # provides the `funcodec` package
```

## 3. Assets: codec, pretrained LM, checkpoints

The FunCodec tokenizer, the pretrained LauraTSE checkpoint and the trained
TSE-Omni checkpoints are *not* stored in git. Put them under `assets/`:

```
assets/
├── codec_config/{config.yaml,model.pth}        # FunCodec tokenizer
├── pretrain/laura_tse_librispeech_dm_e_100.pth # LauraTSE init (audio-only pretrain)
└── checkpoints/                                # TSE-Omni checkpoints (see below)
```

If they already exist somewhere on the machine, just link them:

```bash
bash scripts/setup_assets.sh --assets-from /path/to/existing/assets
```

Otherwise download from Hugging Face (dataset `AlexWu/tseomni`):

```bash
bash scripts/setup_assets.sh --download true
```

Checkpoints shipped for the paper scenarios:

| scenario | path |
| --- | --- |
| audio + visual + transcript (Vox2) | `assets/checkpoints/trimodal/omni_vox2_trimodal/model_dict_best.pt` |
| trimodal (YGD) | `assets/checkpoints/trimodal/omni_ygd_trimodal_gated_text/model_dict_best.pt` |
| switch / missing visual cue | `assets/checkpoints/switch/switch_add_token_from_omni/model_dict_best.pt` |
| visual occlusion | `assets/checkpoints/vocc/model_dict_best.pt` |
| Qwen2.5 backbone | `assets/checkpoints/qwen2.5_small_vc/` |

## 4. Quick start

### 4.1 Environment

```bash
cp configs/paths.env.example configs/paths.env   # edit to your machine
source scripts/_env.sh                           # PYTHONPATH + data roots
```

### 4.2 Inference (visual / switch)

```bash
bash scripts/infer.sh --mode switch \
  --mix_wav_scp      data/dump/wavs/lrs3_en_2spk_test_list/mix_clean.scp \
  --ref_wav_scp      data/dump/wavs/lrs3_en_2spk_test_list/aux_s1.scp \
  --visual_sync_scp  data/funcodec/lrs3_en/test_vsr_continous_feat/test_all_vsr_feat.scp \
  --model_ckpt       assets/checkpoints/switch/switch_add_token_from_omni/model_dict_best.pt \
  --output_dir       outputs/switch-demo --num_proc 1 --gpus "cuda:0"
```

Output: `outputs/switch-demo/wavs/*.wav`.

### 4.3 Training

```bash
bash scripts/train.sh --mode vox2 \
  --gpu_id 0,1,2,3 --batch_size 32 --epochs 600 \
  --exp_name vox2-lauratse
```

Output: `runs/vox2-lauratse/` (checkpoints + `train.log`).

### 4.4 Evaluation

```bash
bash scripts/evaluate.sh --wav-dir outputs/switch-demo/wavs \
  --ref-dir  /path/to/clean/s1 \
  --ref-text /path/to/transcripts.txt \
  --out-dir  outputs/switch-demo/eval \
  --metrics  dnsmos,wer,wavlm,wespeaker
```

Output: `summary.json`, `summary.md` and per-metric CSV/log files.

## 5. Data

Scp lists and FunCodec tokens follow the original LauraTSE convention:

```
<utt_id> <path>                     # audio / npy scp, space separated
```

Preparing a new corpus is a four-step pipeline (mixture simulation,
list generation, codec tokens, visual features); see
[docs/data.md](docs/data.md) and the per-dataset recipes in
[`dataprep/`](dataprep/README.md). Small evaluation lists (`data/`,
`data_dpo/`) ship with the repository; the corpora themselves are not
redistributed.

## 6. Models

`--model_name` selects the architecture; the mapping lives in
[`src/model_registry.py`](src/model_registry.py).

| `--model_name` | backbone | used for |
| --- | --- | --- |
| `laura_tse` (default) | LauraTSE (Conformer + LM) | unified A/V/T cue model |
| `laura_front_align_omni` | LauraTSE | audio / visual cue, occlusion, streaming |
| `laura_front_align_omni_trimodal` | LauraTSE | audio + visual + transcript, gesture |
| `laura_front_align_switch` | LauraTSE | target-speaker switch, missing cue |
| `laura_front_align_omni_trimodal_gesture` | LauraTSE + LSTM | gesture-cue TSE |
| `qwen2_omni_av` | Qwen2.5 | LLM-backbone ablation |

## 7. Documentation

| document | contents |
| --- | --- |
| [docs/data.md](docs/data.md) | data layout, scp formats, preprocessing pipeline |
| [docs/training.md](docs/training.md) | training modes, config keys, checkpoint/resume, DPO |
| [docs/inference.md](docs/inference.md) | inference modes, enrolment settings, streaming |
| [docs/evaluation.md](docs/evaluation.md) | metrics, prerequisites, output format |
| [docs/experiments.md](docs/experiments.md) | switch / occlusion / attention probes |
| [docs/architecture.md](docs/architecture.md) | model and token layout |
| [docs/migration.md](docs/migration.md) | what changed vs. the original code drops |

## 8. Acknowledgements

Built on [LauraTSE](https://github.com/Beilong-Tang/lauraTSE_code) (codec and
scp format), [FunCodec](https://github.com/modelscope/FunCodec) (tokenizer and
training framework) and
[ClearerVoice-Studio](https://github.com/modelscope/ClearerVoice-Studio)
(dataloader / training loop).
