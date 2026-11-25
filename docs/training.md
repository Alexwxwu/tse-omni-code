# Training

One entry point: `scripts/train.sh` (python entry `src/train/main.py`).
The dataset/scenario is chosen with `--mode`; the architecture with
`--model_name` (see `src/model_registry.py`).

## 1. Modes

| `--mode` | data mode (dataloader class) | default `--model_name` | notes |
| --- | --- | --- | --- |
| `vox2` | `normal` | `laura_front_align_omni` | VoxCeleb2 EN, VSR front-end features |
| `vox2_vocc` | `vocc_vox2` | `laura_front_align_omni` | VoxCeleb2 with visual occlusion |
| `avhubert_vox2` | `normal` | `laura_front_align_omni` | VoxCeleb2 with AV-HuBERT features |
| `lrs3` | `normal` | `qwen2_omni_av` | LRS3 EN (`--Laura 0`) |
| `lrs3_vocc` | `vocc_lrs3` | `laura_front_align_omni` | LRS3 occlusion |
| `lrs3_avhubert` | `normal` | `laura_front_align_omni` | LRS3 AV-HuBERT features |
| `lrs3_switch` | `switch` | `laura_front_align_switch` | csv-based switch set |
| `scale` | `scale` | `qwen2_omni_av` | scaled Vox2 set |
| `trimodal_vox2` | `scale_trimodal` | `laura_front_align_omni_trimodal` | audio+visual+transcript |
| `trimodal_ygd` | `scale_trimodal` | `laura_front_align_omni_trimodal` | YGD + gesture |
| `ygd` | `normal` | `laura_front_align_omni` | YGD omni |

Each mode has sane defaults (GPU list, batch size, learning rate, output
directory); everything can be overridden on the command line.

The solver inspects the selected model's `forward` signature and only passes
the tensors it accepts, so the same training loop drives all variants. Models
that take a transcript (`laura_tse`, `*_trimodal`) need a dataset that provides
`transcript_aux`; use the trimodal modes for those, and the audio+visual modes
(vox2/lrs3/ygd) with `laura_front_align_omni`.

## 2. Common options

```
--mode            dataset/scenario (see table)
--model_name      architecture (registry name, optional)
--config          model yaml (default configs/model/laura_tse.yaml)
--continue_from   checkpoint to resume/initialise from (default: pretrained LM)
--exp_name        run name; output goes to runs/<exp_name>
--log_name        explicit output directory (overrides --exp_name)
--gpu_id          0 or 0,1,2,3
--batch_size --lr --epochs --max_length --max_enroll_length
--num_workers --use_tensorboard --accu_grad
--lip_setting (0/1)  --enroll_second <seconds>  --text_direc <dir>
```

Example:

```bash
bash scripts/train.sh --mode lrs3_switch \
  --gpu_id 0,1,2,3 --batch_size 16 --epochs 30 --lr 1e-3 \
  --exp_name switch_sws --model_name laura_front_align_switch
```

## 3. What the trainer does

`src/train/main.py` builds the model (`_funcodec.build_model`), loads optional
pretrained parameters, builds the dataloaders (`data.dataload.get_dataloader`)
and hands everything to `train.Solver`:

* Adam + warmup learning-rate scheduler (`warmup_steps` in the yaml),
* gradient accumulation (`--accu_grad`),
* DDP through `python -m torch.distributed.run` (one process per GPU in `--gpu_id`),
* per-epoch checkpointing into `<log_name>/model_dict_<epoch>.pt` plus
  `model_dict_best.pt` / `model_dict_last.pt`,
* validation loss and (optional) TensorBoard logs.

## 4. Resuming / fine-tuning

`train.sh` checks that every list required by the selected mode exists and
stops with the missing paths (and a pointer to `dataprep/`) instead of failing
inside the dataloader.

`--continue_from` accepts either a full checkpoint (contains `epoch`,
`optim`, `model_state_dict`) or a bare state dict:

```bash
bash scripts/train.sh --mode vox2 --continue_from runs/vox2-lauratse/model_dict_last.pt
```

In this branch the transcript encoder stays frozen and the rest of the network
is fine-tuned. To train from the LauraTSE audio-only pretrain (default), just
omit `--continue_from`; `scripts/_env.sh` fills in
`assets/pretrain/laura_tse_librispeech_dm_e_100.pth`.

## 5. DPO variant

`solver_dpo.py` implements preference optimisation (chosen/rejected codec
sequences, reference model frozen). It expects an SFT checkpoint via
`--continue_from`; wire it by swapping the solver import in
`src/train/main.py`:

```python
# from train.solver import Solver
from train.solver_dpo import Solver
```

The loss is in `src/train/dpo_loss_githubv2.py`.

## 6. Config essentials

`configs/model/laura_tse.yaml` (FunCodec style):

| key | meaning |
| --- | --- |
| `text_encoder*` / `codec_encoder*` | Conformer encoders (6 blocks, 512-d) |
| `model: laura_gen_model` / `model_conf` | decoder LM: 10 layers, 8 heads, `predict_nq: 2` |
| `codec_conf` | tokenizer geometry: 32 quantizers, 1024 codes, 128-d |
| `codec_sampling_ratio` | teacher-forcing ratio during training |
| `codec_token_rate` / `codec_hop_size` | 25 tokens/s, 640 samples per token |

Changing `layer`, `att_unit`, `predict_nq` or `codec_conf` changes the
checkpoint geometry — retrain from scratch after such edits.
