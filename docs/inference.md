# Inference

One entry point: `scripts/infer.sh` (python modules under `src/infer/`).

## 1. Modes

| `--mode` | module | default model | input |
| --- | --- | --- | --- |
| `vanilla` | `infer.infer` | `laura_tse` | mix + audio enrolment |
| `vc` | `infer.infer_visual_cue` | `laura_front_align_omni` | mix + pre-extracted visual features |
| `fromvideo` | `infer.infer_visual_cue_from_video` | `laura_front_align_omni` | mix + video (features computed on the fly) |
| `streaming_fromvideo` | `infer.infer_visual_cue_streaming_from_video` | `laura_front_align_omni` | chunked/streaming |
| `switch` | `infer.infer_visual_cue_switch_from_video` | `laura_front_align_switch` | mix + video with target switch |
| `vocc` | `infer.infer_visual_cue_vocc_from_video` | `laura_front_align_omni` | mix + occluded video |
| `trimodal` | `infer.infer_trimodal` | `laura_front_align_omni_trimodal` | mix + video + transcript |
| `trimodal_gesture` | `infer.infer_trimodal_gesture` | `..._gesture` | mix + video + gesture |

`--model_name` overrides the per-mode default; unknown names fail fast with
the list of registered models.

The switch entry reads its input from a csv + mixture directory rather than
from `--mix_wav_scp`, because it needs the switch time and the three source
videos. Set them with `--switch_csv` / `--switch_audio_dir` (or the
`SWITCH_CSV` / `SWITCH_AUDIO_DIR` environment variables). `LRS3_VIDEO_DIR`
must point at the split directory that contains `<speaker>/<utt>.mp4`
(e.g. `/mnt/Corpus-Upload/lrs3/mp4/test/`); `VOX2_VIDEO_DIR` likewise points at
the VoxCeleb2 video root. Use `--dataset lrs3|vox2` if the csv file name does
not contain the corpus name.

## 2. Common arguments

```
--mix_wav_scp <scp>          mixture list            (required)
--ref_wav_scp <scp>          enrolment audio list    (required)
--visual_sync_scp <scp>      visual feature list     (visual modes)
--text_direc <dir>           transcripts             (trimodal)
--config <yaml>              default configs/model/laura_tse.yaml
--model_ckpt <pt>            required
--codec_model_file/.yaml     default assets/codec_config/*
--output_dir <dir>           default outputs/<mode>-<timestamp>
--num_proc --gpus            parallel workers / GPU list
--sampling 25                codec tokens per second
--max_aux_ds 2               enrolment length (s)
--max_infer_length 4         maximum generated length (s)
--limit_infer_length True    hard stop at max_infer_length
--enroll_stage both_stage    `ar_stage_only` or `both_stage`
--Laura 1                    1 = LauraTSE backbone, 0 = Qwen2 backbone
```

## 3. Enrolment settings

For the visual / switch / occlusion entries the prompt is built from the visual
cue when `--enroll_setting visual_enroll`, otherwise from the audio enrolment
utterance (`audio_enroll`). The trimodal entry additionally supports
`audio_visual_enroll`, `audio_transcript_enroll`,
`visual_transcript_enroll` and `audio_visual_transcript_enroll`.

`--enroll_stage` controls what the synthesis stage sees:

| value | prompt for `syn_audio` | use |
| --- | --- | --- |
| `ar_stage_only` | mixture only | generation must rely on the AR-decoded tokens (self-enrolment) |
| `both_stage` | full enrolment prompt | upper bound / ablation |

## 4. Outputs

```
<output_dir>/wavs/<utt_id>.wav            # generated target speech
```

For the trimodal entry the output is
`<output_dir>/<enroll_setting>/wavs/`. Probe runs append a condition suffix to
the file name (`<utt_id>_mask...`, `<utt_id>_switch_time...`).

## 5. Multi-GPU

`--num_proc` splits the scp across workers (round-robin); `--gpus` assigns one
device per worker (`cuda:0 cuda:1 ...`). Each worker writes its own shard of
wavs, so the number of processes can be changed freely between runs.
