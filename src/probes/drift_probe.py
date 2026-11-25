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

# from tse_inference_visual import TSExtraction

# from tse_inference import TSExtraction
from tse_inference_visual import TSExtraction
import tse_inference_visual as _tiv
# from tse_inference_visual_v_conformer import TSExtraction

sys.path.insert(0, os.environ.get('SEMO_DIR', os.path.expanduser('~/SEMO-621')))
from visual_frontend.visual_frontend import VisualFrontend
sys.path.insert(0, os.path.join(os.environ.get('SEMO_DIR', os.path.expanduser('~/SEMO-621')), 'data_preparation'))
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
        _semo = os.environ.get('SEMO_DIR', os.path.expanduser('~/SEMO-621'))
        obj_dir = os.path.join(_semo, 'data_preparation', 'Asset', 'object_image_sr')
        obj_mask_dir = os.path.join(_semo, 'data_preparation', 'Asset', 'object_mask_x4')
        _, occluder_img, occluder_mask = get_occluders(obj_dir, obj_mask_dir, state=partition)
        alpha_mask = np.expand_dims(occluder_mask, axis=2)
        alpha_mask = np.repeat(alpha_mask, 3, axis=2) / 255.0
    
    # 读取视频并应用mask
    captureObj = cv.VideoCapture(videoFile)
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

        
        # out = torch.squeeze(outputBatch, dim=1)
        # visual_features = out.cpu().numpy()
        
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

     
    parser.add_argument("--output_dir", type=str)

    parser.add_argument("--config", type=str)
    parser.add_argument("--codec_dir", type=str, default=None,
                        help="ground-truth codec dir (default: $SWITCH_CODEC_DIR)")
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
    parser.add_argument("--model_name", type=str, default="laura_front_align_switch",
                        help="model registered in src/model_registry.py")


     


     
 
    ## DDP
    parser.add_argument("--num_proc", type=int, default=4)
    parser.add_argument(
        "--gpus", nargs="+", default=["cuda:0", "cuda:1", "cuda:2", "cuda:3"]
    )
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
    limit_infer_length = os.environ.get("SWS_DRIFT_LIMIT", "1") == "1"
    print(f"args: {args}")
    # args.max_aux_ds = 3
    # args.max_aux_ds = 1
    # device setup
     
    device = args.gpus[rank % len(args.gpus)]
    # data for each process setup
 
    # logger
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    # load model
    logger.info("loading model")
    tse = TSExtraction(args, args.model_ckpt, device, logger)
    if os.environ.get("SWS_PROBE_INT","none") not in ("","none"):
        from probes import sws_int
        sws_int.install(tse.model, os.environ.get("SWS_PROBE_TAG","unknown"))
    if os.environ.get("SWS_PROBE_PROB", "0") == "1":
        from probes import sws_prob
        sws_prob.set_out(os.environ.get("SWS_PROBE_PROB_OUT", "/tmp/sws_prob.jsonl"))
        sws_prob.install(tse.model, os.environ.get("SWS_PROBE_TAG", "unknown"))
    if os.environ.get("SWS_PROBE_TF", "0") == "1":
        from probes import sws_tf
        sws_tf.install(tse.model,
                       "os.environ.get('SWITCH_CODEC_DIR', os.path.join(_REPO_ROOT, 'data_dpo', 'funcodec', 'lrs3_en_switch'))",
                       os.environ.get("SWS_PROBE_TF_OUT", "/tmp/sws_tf.jsonl"))
    # Attention-mass probe (R1.1): teacher-forced forward pass that records how
    # much attention goes to cue / mixture / generated history around the switch.
    # It replaces decode_codec_visual_cue, so the written wav is a dummy.
    _attn_ctx = None
    if os.environ.get("SWS_ATTN", "0") == "1":
        from probes import attention_probe
        _attn_codec_dir = args.codec_dir or os.environ.get(
            "SWITCH_CODEC_DIR", os.path.join(_REPO_ROOT, "data_dpo", "funcodec", "lrs3_en_switch"))
        attention_probe.install(tse.model, _attn_codec_dir,
                                os.environ.get("SWS_ATTN_OUT", "/tmp/sws_attn.jsonl"))
        _attn_ctx = attention_probe
        print(f"[probe] attention probe installed (codec_dir={_attn_codec_dir})")

    if os.environ.get("SWS_PROBE_GREEDY", "0") == "1":
        tse.sampling = False
        print("[probe] greedy decoding enabled")
    if os.environ.get("SWS_PROBE_NOSYNTH", "1") == "1":
        def _dummy_syn(codec, text, text_lengths, codec_model=None, continual_length=None):
            return torch.zeros(1, 1, max(16000, int(codec.shape[1] * 640)))
        tse.model.syn_audio = _dummy_syn

    # Forced-length decoding: ban the EOS token and decode exactly the number of
    # frames implied by the mixture length. Used to test whether the ~6-8 s
    # stopping point is a learned length prior rather than a capacity limit.
    _FORCE_FRAMES = [None]
    if os.environ.get("SWS_PROBE_FORCE_LEN", "0") == "1":
        _m = tse.model
        _eos = int(_m.codebook_size + _m.sos_eos)
        _orig_dec = _m.decode_codec_visual_cue
        def _forced_dec(*a, **kw):
            kw["max_length"] = int(_FORCE_FRAMES[0] or 750)
            return _orig_dec(*a, **kw)
        _m.decode_codec_visual_cue = _forced_dec
        _orig_samp = _m.sampling_ids
        def _masked_samp(ws, sampling=True, beam_size=1):
            ws = ws.clone()
            ws[_eos] = -1e9
            return _orig_samp(ws, sampling, beam_size)
        _m.sampling_ids = _masked_samp
        print("[probe] forced-length decoding on, eos id", _eos)
    # mel spec
    mel_spec = MelSpec(**args.mel_config)

    _DS = os.environ.get("SWS_DRIFT_DATASET", "lrs3")
    lrs3_mp4_base_dir = '/mnt/Corpus-Upload/lrs3/mp4/'
    vox2_mp4_base_dir = '/mnt/Corpus-Upload/Voxceleb2/origin/video/'
    longlrs3_mp4_base_dir = os.environ.get(
        "SWS_DRIFT_MP4DIR",
        '/mnt/users/hccl.local/wwu/AVTSE_Momentum/lrs3_very_long_testset/mp4/')
    if _DS == "longlrs3":
        mixture_switch_csv = os.environ.get(
            "SWS_DRIFT_CSV",
            '/mnt/users/hccl.local/wwu/AVTSE_Momentum/lrs3_very_long_testset_scripts/testset2mix.csv')
        mixture_switch_base_dir = os.environ.get(
            "SWS_DRIFT_MIXDIR",
            '/mnt/users/hccl.local/wwu/AVTSE_Momentum/lrs3_very_long_testset/test/mix/')
        with open(mixture_switch_csv) as _f:
            mix_switch_lines = [l for l in _f.readlines() if l.strip()]
    elif _DS == "vox2long":
        mixture_switch_csv = os.environ.get(
            "SWS_DRIFT_CSV",
            '/mnt/users/hccl.local/wwu/switch_memo_testset/data_preparation_switch_lip/creta_long_audio/vox2_long_audio_switch_list.csv')
        mixture_switch_base_dir = os.environ.get(
            "SWS_DRIFT_MIXDIR",
            '/mnt/users/hccl.local/wwu/switch_memo_testset/mixture_switch_long/test/mix/')
        # vox2long csv rows are all fixed-length (vox2 test lines only)
        with open(mixture_switch_csv) as _f:
            mix_switch_lines = [l for l in _f.readlines() if l.startswith("test")]
    else:
        mixture_switch_csv = os.environ.get(
            "SWS_DRIFT_CSV",
            '/mnt/users/hccl.local/wwu/switch_memo_testset/mixture_data_list_3mix_switch_6s_lrs3_test.csv')
        mixture_switch_base_dir = os.environ.get(
            "SWS_DRIFT_MIXDIR",
            '/mnt/users/hccl.local/wwu/switch_memo_testset/mixture_switch_long_lrs3/test/mix/')
        with open(mixture_switch_csv) as _f:
            mix_switch_lines = [l for l in _f.readlines() if l.strip()]
    print(f"[drift] dataset={_DS} csv={mixture_switch_csv} n={len(mix_switch_lines)} mixdir={mixture_switch_base_dir}")
 


    # Inference
    mixture_switch_list = []
    _PROBE_N = int(os.environ.get("SWS_PROBE_N", "0"))
    _PROBE_OUT = os.environ.get("SWS_PROBE_OUT", "/tmp/sws_probe.jsonl")
    _probe_idx = 0
    _probe_skip = int(os.environ.get("SWS_PROBE_SKIP", "0"))
    _probe_seen = 0

    

    
    
    total_rtf = 0.0
    with torch.no_grad(), tqdm.tqdm(mix_switch_lines, desc=f"[inferencing...rank {rank}]") as pbar:
        for paths in pbar:
            
            mix_wav_path = mixture_switch_base_dir + '_'.join(paths.split('\n')[0].replace('/',',').split(',')) + '.wav'
            _parts = paths.strip().split(',')
            if _DS == "lrs3":
                tgt1_video_path = lrs3_mp4_base_dir + _parts[1] + '/' + _parts[2] + '.mp4'
                tgt2_video_path = lrs3_mp4_base_dir + _parts[4] + '/' + _parts[5] + '.mp4'
                tgt3_video_path = lrs3_mp4_base_dir + _parts[7] + '/' + _parts[8] + '.mp4'
            elif _DS == "longlrs3":
                tgt1_video_path = longlrs3_mp4_base_dir + _parts[2] + '.mp4'
                tgt2_video_path = longlrs3_mp4_base_dir + _parts[5] + '.mp4'
                tgt3_video_path = tgt1_video_path
            else:
                tgt1_video_path = vox2_mp4_base_dir + _parts[1] + '/' + _parts[2] + '/' + _parts[3] + '.mp4'
                tgt2_video_path = vox2_mp4_base_dir + _parts[5] + '/' + _parts[6] + '/' + _parts[7] + '.mp4'
                tgt3_video_path = vox2_mp4_base_dir + _parts[9] + '/' + _parts[10] + '/' + _parts[11] + '.mp4'
            switch_time = float(paths.split(',')[-1])
            if _PROBE_N and _probe_idx >= _PROBE_N:
                break
            _probe_idx += 1
           
            # 2. Save audio
            base_name = Path(mix_wav_path).stem + ".wav"
            save_path = args.output_dir / base_name
            # if os.path.exists(save_path):
            #     continue
             # 2. Save audio
            # base_name = Path(mix_wav_path).stem + '_mask'+ mask_type + '_start'+ mask_start + '_len' + mask_len + ".wav"
            # save_path = args.output_dir / base_name
            # if os.path.exists(save_path):
            #     continue

            # 0. Mix Mel -> [1, T,]
            audio, sr = torchaudio.load(mix_wav_path)  # [1,T]
            if limit_infer_length == True:
                audio = audio[:, :int(args.max_infer_length * 16000)]
            # audio = audio[:, :-16000*1]
            mask = torch.tensor([audio.size(1)], dtype=torch.long)
            mix_mel, _ = mel_spec.mel(audio, mask)
            mix_mel = mix_mel.to(device)
        
             
                    # 初始化视觉前端模块
            vf = VisualFrontend()
            vf.load_state_dict(torch.load(os.environ.get('VISUAL_FRONTEND_CKPT',
                                      '/mnt/users/hccl.local/wwu/MuSE/pretrain_networks/visual_frontend.pt'), 
                                        map_location=device))
            # vf = nn.DataParallel(vf)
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
                # switch_time = tgt1_visual_sync.shape[0]
                 
            switch_mixture_length = audio.shape[-1]
            tgt_switch_visual = torch.cat((tgt1_visual_sync[:int(switch_time*25)] , tgt2_visual_sync),dim=0)[:int((switch_mixture_length/16000)*25)].to(device)
 
            if os.environ.get("SWS_PROBE_NOSWITCH", "0") == "1":
                tgt_switch_visual = tgt1_visual_sync[:tgt_switch_visual.shape[0]].to(device)
            # # visual_sync[:] = 0
            exp_with_v_corrupt = os.environ.get("SWS_PROBE_CLEAN", "0") != "1"
            _cue_frames = int(os.environ.get("SWS_PROBE_CUE_FRAMES", "3"))
            if exp_with_v_corrupt:
                tgt_switch_visual[int(switch_time*25)+_cue_frames:] = 0

            # R3.4 cue-strength controls: weaken / mismatch the enrolment prefix
            _pz = float(os.environ.get("SWS_PROBE_PREFIX_ZERO_SEC", "0"))
            if _pz > 0:
                tgt_switch_visual[:int(_pz * 25)] = 0
            if os.environ.get("SWS_PROBE_PREFIX_SWAP", "0") == "1":
                _ep = int(float(os.environ.get("SWS_PROBE_PREFIX_SWAP_SEC", "2")) * 25)
                tgt_switch_visual[:_ep] = tgt2_visual_sync[:_ep].to(device)

            #since we only work on visual mode for switching, just simply set ref_mel to mix_mel
            ref_mel = mix_mel
            # 1. Inference
            start = time.time()
             
            if tgt_switch_visual.dim() ==2:
                tgt_switch_visual = tgt_switch_visual.unsqueeze(0).to(device)
             
            if _attn_ctx is not None:
                _attn_ctx.set_ctx(Path(mix_wav_path).stem, float(switch_time),
                                  int(os.environ.get("SWS_ATTN_W", "30")))
            if os.environ.get("SWS_PROBE_TF", "0") == "1":
                sws_tf.set_ctx(Path(mix_wav_path).stem, int(switch_time * 25))
            if os.environ.get("SWS_PROBE_PROB", "0") == "1":
                from probes import sws_prob as _sp
                _sp.CTX['stem'] = Path(mix_wav_path).stem
                _sp.CTX['gt'] = float(switch_time)
            _FORCE_FRAMES[0] = int(audio.shape[-1] / 16000 * 25) + 4
            output_tuple = tse(mix_mel, ref_mel, tgt_switch_visual, enroll_setting = args.enroll_setting, enroll_length = args.max_aux_ds, enroll_stage = args.enroll_stage, tgt_scp_path = None) 
            if output_tuple[0] == 0:
                print("none!!!")
                continue
            output = output_tuple[0]["gen"].squeeze()  # [T]
            try:
                _dec = output_tuple[1]
                _ids = _dec[0].detach().cpu().tolist() if hasattr(_dec, "detach") else _dec[0].tolist()
                import json as _json
                with open(_PROBE_OUT, "a") as _f:
                    _f.write(_json.dumps({"line": paths.strip(), "switch_time": switch_time,
                                          "seq_len": len(_ids), "tokens": _ids}) + "\n")
            except Exception as _e:
                print("probe capture failed:", _e)
             
            rtf = (time.time() - start) / (len(output) / sr)
            pbar.set_postfix({"RTF": rtf})
            total_rtf += rtf
            # 2. Save audio
            # base_name = Path(mix_wav_path).stem + '_mask'+ mask_type + '_start'+ mask_start + '_len' + mask_len + ".wav"
            base_name = Path(mix_wav_path).stem + '_switch_time' + str(switch_time) + ".wav"

            save_path = args.output_dir / base_name
            sf.write(save_path,normalize(output.cpu().numpy(), audio.numpy().squeeze()),samplerate=sr,)
 

def normalize(output: np.ndarray, mixture: np.ndarray):
    norm = np.linalg.norm(mixture, np.inf)
    return output * norm / np.max(np.abs(output))


if __name__ == "__main__":
    args = parse_args()
    main(args)