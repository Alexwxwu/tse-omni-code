# Architecture

## 1. Overview

```
 mixture wav ──► log-mel ──► Conformer encoder ─┐
                                               ├─► prompt ─► decoder-only LM ─► codec tokens ─► FunCodec decoder ─► wav
 enrolment wav ──► log-mel ──► Conformer encoder ┘                   ▲
 enrolment video ──► VSR front-end (512-d, 25 Hz) ──► VisualConv1D ──┘
 transcript ──► RoBERTa (frozen) ────────────────────────────────────┘
```

* **Audio codec**: FunCodec `audio_codec-encodec-zh_en-general-16k-nq32ds640`
  — 25 tokens/s, 32 quantizers, 1024-entry codebook, 128-d embeddings.
* **Acoustic encoders**: 6-block Conformer, 512-d, 8 heads.
* **Visual encoder**: five residual `VisualConv1D` blocks over pre-extracted
  512-d VSR features (25 Hz), projected to the LM width.
* **LM**: decoder-only Transformer, 10 layers, 512-d, 8 heads; predicts the
  first `predict_nq = 2` codec quantizers per frame.

## 2. Prompt layout

```
[ sos/eos ][ enrolment cue(s) ][ sep ][ mixture audio ][ task id ][ generated tokens ... ]
```

* `visual_enroll`: `visual_aux` (cue) + `sep` + mixture audio.
* `audio_enroll`: enrolment-audio embedding + `sep` + mixture audio.
* trimodal variants insert both cue types; the ordering is defined in
  `build_llm_io_inference` in the model file.
* `task_id` marks the beginning of generation; `sos_eos` is shared.

Positions inside the prompt determine the attention groups used by
`src/probes/attention_probe.py` (`cue`, `sep`, `mix`, `task`, `hist`).

## 3. Self-enrolment (why switch works)

The LM is trained to predict the target tokens while the visual stream is
corrupted/absent after the switch point. At inference `enroll_stage=ar_stage_only`
gives the synthesis stage *only* the mixture, so the already-generated codec
tokens — fused with their aligned visual frames — become the reference. The
attention probe measures exactly this shift (cue 17% → 10%, history 33% → 43%
across the last two layers in the paper).

## 4. Model files

| file | role |
| --- | --- |
| `models/laura_tse.py` | main-line unified model (all A/V/T cue combinations) |
| `models/laura_model_only_clean_front_align_omni.py` | audio+visual cue |
| `models/laura_model_only_clean_front_align_omni_trimodal.py` | + transcript / gesture |
| `models/laura_model_only_clean_front_align_switch.py` | switch / missing cue |
| `models/qwen2_model_omni_av.py` | Qwen2.5 backbone ablation |

`model_registry.py` is the only place that maps a `--model_name` to a module;
`_funcodec.build_model` never hard-codes an import.
