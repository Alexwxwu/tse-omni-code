## Inference python scripts
import os
import sys 
_SRC_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_REPO_ROOT = os.path.dirname(_SRC_ROOT)
sys.path.insert(0, _SRC_ROOT)
sys.path.insert(0, os.path.join(_SRC_ROOT, "bin"))

import argparse
import logging
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F
import tqdm
import time
import numpy as np
from pathlib import Path

import torchaudio
import soundfile as sf
from utils.utils import AttrDict, update_args, setup_seed

# Base repo path for auxiliary data lookups (override with LAURA_CODE_ROOT).
CODE_ROOT = os.environ.get('TSE_OMNI_ROOT', _REPO_ROOT)

from tse_inference_trimodal_gesture import TSExtraction

from utils.utils import get_source_list
from utils.mel_spectrogram import MelSpec
from infer._scp import join_scps

MEL_len = 63
gesture_FPS = 15
lip_FPS = 25 
aux_upsample_factor = MEL_len/lip_FPS

def _str2bool(v):
    """argparse bool: accepts True/False/1/0/yes/no."""
    if isinstance(v, bool):
        return v
    return str(v).lower() in ("1", "true", "yes", "y")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mix_wav_scp", type=str, default = None)
    parser.add_argument("--ref_wav_scp", type=str, default = None)
    parser.add_argument("--visual_sync_scp", type=str, default = None)
    parser.add_argument("--text_direc", type=str, default = None)
     

    parser.add_argument("--output_dir", type=str)

    parser.add_argument("--config", type=str)
    parser.add_argument("--model_ckpt", type=str)

    parser.add_argument('--codec_model_file', type=str, required=True)
    parser.add_argument('--codec_config_file', type=str, required=True)

    parser.add_argument("--sampling", default=25, type=int)
    parser.add_argument("--beam_size", default=1, type=int)
    
    parser.add_argument("--max_aux_ds", default=2, type=int)
    parser.add_argument("--enroll_setting", default= 'visual_enroll', type=str)
    parser.add_argument("--max_infer_length", default= 4, type=int)
    parser.add_argument("--limit_infer_length", default=False, type=_str2bool)
    parser.add_argument("--enroll_stage", default='ar_stage_only', type=str)
    parser.add_argument("--Laura", default=1, type=str)

    ## DDP
    parser.add_argument("--num_proc", type=int, default=4)
    parser.add_argument(
        "--gpus", nargs="+", default=["cuda:0", "cuda:1", "cuda:2", "cuda:3"]
    )
    parser.add_argument("--model_name", type=str, default=None,
                        help="model name in MODEL_REGISTRY (src/model_registry.py); "
                             "overrides env LAURA_MODEL_NAME / default")
    args = parser.parse_args()
    return args

def main(args):
    print(args)
    args.init_param = [f"{args.codec_model_file}:quantizer.rq.model:quantizer_codebook"]
    os.makedirs(args.output_dir, exist_ok=True)
    setup_seed(1234, 0)
    # mp.spawn(inference, args=(args,), nprocs=args.num_proc, join=True)
    inference(rank=0, args=args)
    print("done!")

 
def pick_random_span(self, s: str, k_min: int = 3, k_max: int = 6) -> str:
            words = s.strip().split()
            n = len(words)
            if n == 0:
                return ""
            # 句子很短，直接返回全部
            if n <= k_min:
                return " ".join(words)
            # 实际可用的最大长度不超过句长
            k_max_eff = min(k_max, n)
            k_min_eff = min(k_min, k_max_eff)
            # 随机选择一个长度
            import random
            k = random.randint(k_min_eff, k_max_eff)
            # 起始下标随机，但要保证 end 不越界
            max_start = n - k
            start = random.randint(0, max_start)
            end = start + k
            return " ".join(words[start:end])

def inference(rank, args):
    # update args to contain config
    update_args(args, args.config)
    args = AttrDict(**vars(args))
    args.output_dir = Path(args.output_dir)
    limit_infer_length = args.limit_infer_length
    limit_infer_length = True
    
    print(f"args: {args}")
    args.max_aux_ds = 2
    # device setup
     
    device = args.gpus[rank % len(args.gpus)]
    # data for each process setup

    if not args.visual_sync_scp:
        raise SystemExit("--visual_sync_scp is required for this mode")

    def _text_path(uid, mix_path, vis_path):
        if ('vox2_en' in args.mix_wav_scp) or ('lrs3_en' in args.mix_wav_scp):
            return args.text_direc + mix_path.split('/')[-3] + '/s1/' + os.path.basename(mix_path).replace('.wav', '.txt')
        return args.text_direc + '/'.join(vis_path.split('/')[-3:]).replace('.npy', '.txt')

    scp_list = join_scps(args.mix_wav_scp, args.ref_wav_scp, args.visual_sync_scp,
                         extra_fn=_text_path)
    scp = scp_list[rank::args.num_proc]
    # logger
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    # load model
    logger.info("loading model")
    
    tse = TSExtraction(args, args.model_ckpt, device, logger)
    # mel spec
    mel_spec = MelSpec(**args.mel_config)
 

    # Inference
    total_rtf = 0.0
    with torch.no_grad(), tqdm.tqdm(scp, desc=f"[inferencing...rank {rank}]") as pbar:
        for paths in pbar:
            mix_wav_path, ref_wav_path, visual_sync_path, text_path = paths
            # 2. Save audio
            base_name = Path(mix_wav_path).stem + ".wav"
            save_path = args.output_dir / base_name
            if os.path.exists(save_path):
                continue

            # 0. Mix Mel -> [1, T,]
            audio, sr = torchaudio.load(mix_wav_path)  # [1,T]
            if limit_infer_length == True:
                audio = audio[:, :int(args.max_infer_length * 16000)]
            mask = torch.tensor([audio.size(1)], dtype=torch.long)
            mix_mel, _ = mel_spec.mel(audio, mask)
            mix_mel = mix_mel.to(device)
        
            # 1. Ref Mel -> [1,T,D]
            audio, sr = torchaudio.load(ref_wav_path)  # [1,T]
            if args.max_aux_ds is not None:
                audio = audio[:, -int(args.max_aux_ds * 16000):]
    
            mask = torch.tensor([audio.size(1)], dtype=torch.long)
            ref_mel, _ = mel_spec.mel(audio, mask)
            ref_mel = ref_mel.to(device)

            with open(text_path, 'r', encoding='utf-8') as file:
                full_text = file.readlines()[0].split('\n')[0]
            transcript_aux = full_text
            if 'avhubert' in args.visual_sync_scp:
                visual_sync = np.load(visual_sync_path)
                visual_sync =  torch.from_numpy(visual_sync).to(torch.long)# [T,N]
            
            else:
                if  ('YGD'in visual_sync_path) or ('ygd_en'in visual_sync_path):
                    lip_setting = False
                else:
                    lip_setting = True
                if lip_setting:
                    visual_sync = np.load(visual_sync_path)
                    visual_sync =  torch.from_numpy(visual_sync).to(torch.float)# [T,N]
                    visual_sync = visual_sync.unsqueeze(0).to(device)
            
                else:
                    gesture_upsample_factor = lip_FPS/gesture_FPS
                    visual_sync = np.load(visual_sync_path)
                    visual_sync = visual_sync.reshape(visual_sync.shape[0], 30)
                     
                    visual_sync =  torch.from_numpy(visual_sync).to(torch.float)# [T,N]
                    visual_sync = visual_sync.unsqueeze(0).to(device)
                    visual_sync = visual_sync.permute(0,2,1)
                    visual_sync = F.interpolate(visual_sync, int((gesture_upsample_factor * visual_sync.shape[-1])), mode='linear').to(device)
                    visual_sync = F.pad(visual_sync, (0, int(args.max_infer_length * lip_FPS) - visual_sync.shape[-1])).to(device)
                    visual_sync = visual_sync.permute(0,2,1)
                    
                    # visual_sync[:,50:] = 0

            # 1. Inference
            start = time.time()
            if ('Voxceleb2'in mix_wav_path) or ('vox2'in mix_wav_path):
                tgt_scp_dir = f'{CODE_ROOT}/data_dpo/funcodec/vox2_en/test_scale/0/'
                tgt_scp_path = tgt_scp_dir + mix_wav_path.split('/')[-1].replace('.wav','.npy')
            elif ('YGD'in mix_wav_path) or ('ygd_en'in mix_wav_path):
                tgt_scp_dir = f'{CODE_ROOT}/data_dpo/funcodec/ygd_en/test/0/'
                tgt_scp_path = tgt_scp_dir + visual_sync_path.split('/')[-1].replace('.wav','.npy')
            else:
                tgt_scp_dir = f'{CODE_ROOT}/data_dpo/funcodec/lrs3_en_new/test/0/'
                tgt_scp_path = tgt_scp_dir + mix_wav_path.split('/')[-1].replace('.wav','.npy')
            output_tuple = tse(mix_mel, ref_mel, visual_sync, transcript_aux, enroll_setting = args.enroll_setting, enroll_length = args.max_aux_ds, enroll_stage = args.enroll_stage,tgt_scp_path=None)
            if output_tuple[0] == 0:
                print("none!!!")
                continue
            output = output_tuple[0]["gen"].squeeze()  # [T]
             
            rtf = (time.time() - start) / (len(output) / sr)
            pbar.set_postfix({"RTF": rtf})
            total_rtf += rtf

            # 2. Save audio
            base_name = Path(mix_wav_path).stem + ".wav"
            save_path = args.output_dir / base_name

            if isinstance(output, torch.Tensor):
                out_np = output.detach().cpu().numpy()
            else:
                out_np = output

            if isinstance(audio, torch.Tensor):
                audio_np = audio.detach().cpu().numpy()
            else:
                audio_np = audio

            sf.write(save_path,normalize(out_np, audio_np.squeeze()),samplerate=sr,)
            
            # sf.write(
            #     save_path,
            #     normalize(output.cpu().numpy(), audio.numpy().squeeze()),
    logger.info(
        f"Finished generation of {len(scp)} utterances (RTF = {total_rtf / len(scp):.03f})."
    )

def normalize(output: np.ndarray, mixture: np.ndarray):
    norm = np.linalg.norm(mixture, np.inf)
    return output * norm / np.max(np.abs(output))

if __name__ == "__main__":
    args = parse_args()
    main(args)
