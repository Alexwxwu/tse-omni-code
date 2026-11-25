## Inference python scripts
import os
import sys 
_SRC_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_REPO_ROOT = os.path.dirname(_SRC_ROOT)
sys.path.insert(0, _SRC_ROOT)
sys.path.insert(0, os.path.join(_SRC_ROOT, "bin"))

import argparse
import cv2 as cv
import logging
import torch
import torch.multiprocessing as mp
import tqdm
import time
import numpy as np
from pathlib import Path

import torchaudio
import soundfile as sf
from utils.utils import AttrDict, update_args, setup_seed

# Base repo path for auxiliary data lookups (override with LAURA_CODE_ROOT).
CODE_ROOT = os.environ.get('TSE_OMNI_ROOT', _REPO_ROOT)

from tse_inference_visual import TSExtraction

# External SEMO-621 repo (video frontend / perturbation helpers); override with SEMO_DIR.
_SEMO_DIR = os.environ.get('SEMO_DIR', os.path.expanduser('~/SEMO-621'))
sys.path.append(_SEMO_DIR)
from visual_frontend.visual_frontend import VisualFrontend
sys.path.append(os.path.join(_SEMO_DIR, 'data_preparation'))
from Visual_perturb import *

from utils.utils import get_source_list
from utils.mel_spectrogram import MelSpec

def process_video_with_mask(videoFile, test_ds_rate, params, mask_type, mask_start, mask_length, partition):
    """
    处理带有mask的视频并提取特征
    """
    roiSize = params["roiSize"]
    normMean = params["normMean"]
    normStd = params["normStd"]
    vf = params["vf"]
    device = params["device"]
    
    # 获取遮挡物（如果是部分遮挡）
    occluder_img = None
    alpha_mask = None
    if mask_type == 1:
        obj_dir = '/mnt/users/hccl.local/wwu/SEMO-621/data_preparation/Asset/object_image_sr'
        obj_mask_dir = '/mnt/users/hccl.local/wwu/SEMO-621/data_preparation/Asset/object_mask_x4'
        _, occluder_img, occluder_mask = get_occluders(obj_dir, obj_mask_dir, state=partition)
        alpha_mask = np.expand_dims(occluder_mask, axis=2)
        alpha_mask = np.repeat(alpha_mask, 3, axis=2) / 255.0
    
    # 读取视频并应用mask
    if not os.path.isfile(videoFile):
        raise SystemExit(f"[switch] video not found: {videoFile}")
    captureObj = cv.VideoCapture(videoFile)
    if not captureObj.isOpened():
        raise SystemExit(f"[switch] cannot open video: {videoFile}")
    roiSequence = []
    roiSequence_vclean = []
    frame_idx = 0
    
    while captureObj.isOpened():
        ret, frame = captureObj.read()
        if not ret:
            break
        
        # 提取基础ROI
        grayed = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        grayed = grayed / 255
        grayed = cv.resize(grayed, (roiSize * 2, roiSize * 2))
        base_roi = grayed[
            int(roiSize - (roiSize / 2)) : int(roiSize + (roiSize / 2)),
            int(roiSize - (roiSize / 2)) : int(roiSize + (roiSize / 2)),
        ]
        if mask_type == -1:
            roiSequence_vclean.append(base_roi)
            frame_idx += 1
        # 应用mask
        else:
            masked_roi = apply_mask_to_frame(
                base_roi, test_ds_rate, mask_type, frame, roiSize, partition, 
                mask_start, mask_length, frame_idx, occluder_img, alpha_mask
            )
            
            roiSequence.append(masked_roi)
            frame_idx += 1
    
    captureObj.release()
    if not roiSequence_vclean and not roiSequence:
        raise SystemExit(f"[switch] no frames decoded from {videoFile}")

    # 提取视觉特征
    if mask_type!= -1 and len(roiSequence) > 0:
        inp = np.stack(roiSequence, axis=0)
        inp = np.expand_dims(inp, axis=[1, 2])
        inp = (inp - normMean) / normStd
        inputBatch = torch.from_numpy(inp).float().to(device)
        
        vf.eval()
        with torch.no_grad():
            outputBatch = vf(inputBatch)
        out = torch.squeeze(outputBatch, dim=1).to(device)
        return out
    else:

        inp = np.stack(roiSequence_vclean, axis=0)
        inp = np.expand_dims(inp, axis=[1, 2])
        inp = (inp - normMean) / normStd
        inputBatch = torch.from_numpy(inp).float().to(device)
        
        vf.eval()
        with torch.no_grad():
            outputBatch = vf(inputBatch)
        out = torch.squeeze(outputBatch, dim=1).to(device)
        return out

        
        # 保存特征
        # np.save(outputFile, visual_features)

def apply_mask_to_frame(roi, test_ds_rate, mask_type, original_frame, roiSize, partition, mask_start, mask_length, frame_idx, 
                       occluder_img=None, alpha_mask=None):
    """
    应用不同类型的mask到帧上
    
    Args:
        roi: 当前帧的ROI区域
        mask_type: 遮挡类型 (0:full_mask, 1:occluded, 2:low resolution)
        original_frame: 原始帧
        roiSize: ROI尺寸
        partition: 数据集分区 (train/val/test)
        mask_start: mask开始帧
        mask_length: mask持续时间
        frame_idx: 当前帧索引
        occluder_img: 遮挡物图像
        alpha_mask: 遮挡物遮罩
    """
    import random
    import torchvision
    from skimage.util import random_noise
    import sys
    
    # 如果不在mask范围内，直接返回原始ROI
    if frame_idx < mask_start or frame_idx >= mask_start + mask_length:
        return roi
    
    if mask_type == 0:  # full_mask (全遮挡)
        return np.zeros_like(roi)
    
    elif mask_type == 1:  # occluded (部分遮挡)
        if occluder_img is None or alpha_mask is None:
            # 如果没有提供遮挡物，使用默认的全遮挡
            return np.zeros_like(roi)
        
        frame_resized = cv.resize(original_frame, (roiSize * 2, roiSize * 2))
        roi_color = frame_resized[
            int(roiSize - (roiSize / 2)) : int(roiSize + (roiSize / 2)),
            int(roiSize - (roiSize / 2)) : int(roiSize + (roiSize / 2)),
        ]
        
        if partition != "test":
            offset_x = random.uniform(13, 17)
            offset_y = random.uniform(13, 17)
            x = random.uniform(roiSize / 2 - 5, roiSize / 2 + 5)
            y = random.uniform(roiSize / 2 - 5, roiSize / 2 + 5)
        else:
            offset_x = 15
            offset_y = 15
            x = roiSize / 2
            y = roiSize / 2
        
        # 应用遮挡
        roi_color = overlay_image_alpha(
            roi_color,
            occluder_img,
            int(x - offset_x),
            int(y - offset_y),
            alpha_mask,
        )
        roi_masked = cv.cvtColor(roi_color, cv.COLOR_BGR2GRAY)
        return roi_masked / 255
    
    elif mask_type == 2:  # low resolution (低分辨率)
        frame_resized = cv.resize(original_frame, (roiSize * 2, roiSize * 2))
        roi_color = frame_resized[
            int(roiSize - (roiSize / 2)) : int(roiSize + (roiSize / 2)),
            int(roiSize - (roiSize / 2)) : int(roiSize + (roiSize / 2)),
        ]
        
        if partition != "test":
            if random.random() < 0.5:
                # 添加高斯噪声
                var = random.uniform(0.02, 0.2)
                roi_color = random_noise(
                    roi_color, mode="gaussian", mean=0, var=var, clip=True
                ) * 255
                roi_color = np.uint8(roi_color)
            else:
                # 高斯模糊
                blur = torchvision.transforms.GaussianBlur(
                    kernel_size=(13, 13), sigma=(4, 8)
                )
                roi_tensor = torch.tensor(roi_color).unsqueeze(0).permute(0, 3, 1, 2)
                roi_blurred = blur(roi_tensor).permute(0, 2, 3, 1).squeeze(0).numpy()
                roi_color = roi_blurred
        else:
            # 测试时使用固定的低分辨率处理
            times = test_ds_rate
            roi_color = cv.resize(roi_color, (roiSize // times, roiSize // times))
            roi_color = cv.resize(roi_color, (roiSize, roiSize))
        
        roi_masked = cv.cvtColor(roi_color, cv.COLOR_BGR2GRAY)
        return roi_masked / 255
    
    else:
        sys.exit("error: unknown mask type", mask_type)
    
 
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
    parser.add_argument("--dataset", choices=["auto", "lrs3", "vox2"], default="auto",
                        help="csv layout; auto infers from the csv file name")
    parser.add_argument("--switch_csv", type=str,
                        default=os.environ.get("SWITCH_CSV",
                            "/mnt/users/hccl.local/wwu/switch_memo_testset/mixture_data_list_3mix_switch_6s_lrs3_test.csv"),
                        help="csv listing the three sources and the switch time")
    parser.add_argument("--switch_audio_dir", type=str,
                        default=os.environ.get("SWITCH_AUDIO_DIR",
                            "/mnt/users/hccl.local/wwu/switch_memo_testset/mixture_switch_long_lrs3/test/mix/"),
                        help="directory with the switch mixtures")

     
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
    parser.add_argument("--Laura", default=0, type=str)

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

def inference(rank, args):
    # update args to contain config
    update_args(args, args.config)
    args = AttrDict(**vars(args))
    args.output_dir = Path(args.output_dir)
    limit_infer_length = args.limit_infer_length
    limit_infer_length = True
    print(f"args: {args}")
    # device setup
     
    device = args.gpus[rank % len(args.gpus)]
    # data for each process setup
 
    # logger
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    # load model
    logger.info("loading model")
    tse = TSExtraction(args, args.model_ckpt, device, logger)
    # mel spec
    mel_spec = MelSpec(**args.mel_config)

    lrs3_mp4_base_dir = os.environ.get('LRS3_VIDEO_DIR', '/mnt/Corpus-Upload/lrs3/mp4/')
    vox2_mp4_base_dir = os.environ.get('VOX2_VIDEO_DIR', '/mnt/Corpus-Upload/Voxceleb2/origin/video/')
    mixture_switch_csv = args.switch_csv
    mixture_switch_base_dir = args.switch_audio_dir
    if not os.path.isfile(mixture_switch_csv):
        raise SystemExit(f"switch csv not found: {mixture_switch_csv}")

    # Inference
    mixture_switch_list = []
    
    with open(mixture_switch_csv) as f:
        mix_switch_lines = f.readlines()
    
     
    total_rtf = 0.0
    with torch.no_grad(), tqdm.tqdm(mix_switch_lines, desc=f"[inferencing...rank {rank}]") as pbar:
        for paths in pbar:
            
            fields = paths.strip().split(',')
            mix_wav_path = mixture_switch_base_dir + '_'.join(fields).replace('/', '_') + '.wav'
            # The two csv layouts differ in how a utt id is split across
            # columns, not in the number of fields. --dataset wins; otherwise
            # fall back to the corpus name in the csv path.
            if args.dataset != "auto":
                is_lrs3 = args.dataset == "lrs3"
            else:
                is_lrs3 = "vox2" not in mixture_switch_csv.lower()
            if is_lrs3:
                tgt1_video_path = lrs3_mp4_base_dir + fields[1] + '/' + fields[2] + '.mp4'
                tgt2_video_path = lrs3_mp4_base_dir + fields[4] + '/' + fields[5] + '.mp4'
                tgt3_video_path = lrs3_mp4_base_dir + fields[7] + '/' + fields[8] + '.mp4'
            else:
                tgt1_video_path = vox2_mp4_base_dir + fields[1] + '/' + fields[2] + '/' + fields[3] + '.mp4'
                tgt2_video_path = vox2_mp4_base_dir + fields[5] + '/' + fields[6] + '/' + fields[7] + '.mp4'
                tgt3_video_path = vox2_mp4_base_dir + fields[9] + '/' + fields[10] + '/' + fields[11] + '.mp4'
            switch_time = float(fields[-1])
           
            # 2. Save audio
            base_name = Path(mix_wav_path).stem + ".wav"
            save_path = args.output_dir / base_name
            #     continue
             # 2. Save audio
            #     continue

            # 0. Mix Mel -> [1, T,]
            audio, sr = torchaudio.load(mix_wav_path)  # [1,T]
            if limit_infer_length == True:
                audio = audio[:, :int(args.max_infer_length * 16000)]
            mask = torch.tensor([audio.size(1)], dtype=torch.long)
            mix_mel, _ = mel_spec.mel(audio, mask)
            mix_mel = mix_mel.to(device)
        
             
                    # 初始化视觉前端模块
            vf = VisualFrontend()
            vf.load_state_dict(torch.load('/mnt/users/hccl.local/wwu/MuSE/pretrain_networks/visual_frontend.pt', 
                                        map_location=device))
            vf.to(device)

            # 设置参数
            params = {
                "roiSize": 112, 
                "normMean": 0.4161, 
                "normStd": 0.1688, 
                "vf": vf,
                "device": device,
                "obj_dir": 1,
                "obj_mask_dir": 1
            }

            test_ds_rate = 25
             
            mask_start = 99999 
            mask_len = 99999

            mask_type = -1

            tgt1_visual_sync =  process_video_with_mask(tgt1_video_path, test_ds_rate, params, mask_type, mask_start, mask_len, partition='test')
            tgt2_visual_sync =  process_video_with_mask(tgt2_video_path, test_ds_rate, params, mask_type, mask_start, mask_len, partition='test')
            if switch_time > tgt1_visual_sync.shape[0]:
                print('tgt1_video_path; expect_switch, real_lenghth:', switch_time, tgt1_visual_sync.shape[0])
                 
            switch_mixture_length = audio.shape[-1]
            tgt_switch_visual = torch.cat((tgt1_visual_sync[:int(switch_time*25)] , tgt2_visual_sync),dim=0)[:int((switch_mixture_length/16000)*25)].to(device)
 
            # # visual_sync[:] = 0
            exp_with_v_corrupt = True
            if exp_with_v_corrupt:
                tgt_switch_visual[int(switch_time*25)+3:] = 0

            #since we only work on visual mode for switching, just simply set ref_mel to mix_mel
            ref_mel = mix_mel
            # 1. Inference
            start = time.time()
             
            if tgt_switch_visual.dim() ==2:
                tgt_switch_visual = tgt_switch_visual.unsqueeze(0).to(device)
             
            output_tuple = tse(mix_mel, ref_mel, tgt_switch_visual, enroll_setting = args.enroll_setting, enroll_length = args.max_aux_ds, enroll_stage = args.enroll_stage, tgt_scp_path = None) 
            if output_tuple[0] == 0:
                print("none!!!")
                continue
            output = output_tuple[0]["gen"].squeeze()  # [T]
             
            rtf = (time.time() - start) / (len(output) / sr)
            pbar.set_postfix({"RTF": rtf})
            total_rtf += rtf
            # 2. Save audio
            base_name = Path(mix_wav_path).stem + '_switch_time' + str(switch_time) + ".wav"
            save_path = args.output_dir / base_name
            sf.write(save_path,normalize(output.cpu().numpy(), audio.numpy().squeeze()),samplerate=sr,)
 

def normalize(output: np.ndarray, mixture: np.ndarray):
    norm = np.linalg.norm(mixture, np.inf)
    return output * norm / np.max(np.abs(output))

if __name__ == "__main__":
    args = parse_args()
    main(args)
