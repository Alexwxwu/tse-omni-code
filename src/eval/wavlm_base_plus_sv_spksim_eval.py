#
# Evaluating Speaker Similarity using WavLM base plus https://huggingface.co/microsoft/wavlm-base-plus-sv
#

#################
# Global Config #
#################
WAVLM_BASE_PLUS_SV = os.environ.get("WAVLM_MODEL", "microsoft/wavlm-base-plus-sv")
#===============#
import os 
import sys
sys.path.append(os.path.abspath(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import os.path as op
import numpy as np
import argparse
import tqdm
import glob
import librosa
import pandas as pd
from pathlib import Path

print("Importing")
import torch
import torch.multiprocessing as mp
from transformers import Wav2Vec2FeatureExtractor, WavLMForXVector
print("Done")

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--model', type=str, default=WAVLM_BASE_PLUS_SV,
                   help="HF id or local path of the WavLM speaker-verification model")
    p.add_argument('--test_dir', type = str, required=True)
    p.add_argument('--ref_dir', type = str, required=True)
    p.add_argument('--ref_suffix', type = str, default = 'wav')

    # Output specific
    p.add_argument('--out_dir',type=str, required=True, help = "the directory to put the log results into")

    # ddp 
    p.add_argument('--gpus', nargs="+", default= ["cuda:0"])
    p.add_argument('--num_proc', type = int, default=1)
    p.add_argument('--limit', type = int, default=0, help='0 = all utterances')
    return p.parse_args()

def main(args):
    os.makedirs(str(Path(args.out_dir) / '.temp'), exist_ok=True)
    mp.spawn(run_eval, args=(args,), nprocs=args.num_proc, join = True)
    ## Merge the results
    res = None
    for _r in range(args.num_proc):
        _csv_path = str(Path(args.out_dir) / '.temp' / f"wavlm_base_plus_sv_spksim_temp_{_r}.csv")
        df = pd.read_csv(_csv_path)
        if res is None:
            res = df
        else:
            res = pd.concat([res, df], axis = 0)
    print(f"WavLM Base Plus SV SpkSim:\n{res.describe()}")
    with open(str(Path(args.out_dir)  / "wavlm_base_plus_sv_spksim.txt"), "w") as f:
        print(f"WavLM Base Plus SV SpkSim:\n{res.describe()}", file = f)
    res.to_csv(str(Path(args.out_dir) / f"wavlm_base_plus_sv_spksim.csv"))
    print("Done!")


# def run_eval(rank, args):
#     suffix = args.ref_suffix
   

#     ## Model
#     feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(args.model)
#     model = WavLMForXVector.from_pretrained(args.model)
#     cosine_sim = torch.nn.CosineSimilarity(dim=-1)

#     # device = args.gpus[rank % len(args.gpus)]
#     device = args.gpus[rank % len(args.gpus)]
#     model.to(device)

#     # YGD 特殊处理
#     if 'ygd' in args.ref_dir.lower():
#         # import pdb;pdb.set_trace()
#         #递归扫 ref_dir 下所有 ref 音频：.../MEDgtjpycYg/16421_16613.wav
#         ref_audio_paths = glob.glob(
#             op.join(args.ref_dir, '**', f'*.{suffix}'),
#             recursive=True
#         )
#         # key 形如 MEDgtjpycYg_16421_16613
#         ref_audio_path_dict = {
#             f"{Path(p).parent.name}_{Path(p).stem}": p
#             for p in ref_audio_paths
#         }

#         # ref_audio_paths = glob.glob(os.path.join(args.ref_dir, f'*.{suffix}'))
#         # ref_audio_path_dict = {Path(p).stem: p for p in ref_audio_paths}


#         out_audio_paths = glob.glob(op.join(args.test_dir, '*.wav'))
#         out_audio_path_dict = {Path(p).stem: p for p in out_audio_paths}
#         print(f"Evaluation on len {len(out_audio_path_dict)}")

#         # 从生成 wav 名里抽出 MEDgtjpycYg_16421_16613 这种 key
#         # ygd_pattern = re.compile(r'([A-Za-z0-9]+_\d+_\d+)')
#         # ygd_pattern = re.compile(r'test_test_([A-Za-z0-9_\-+]+_\d+_\d+)')
#         # import pdb;pdb.set_trace()
#         res = []
#         for _k, _out_path in tqdm.tqdm(out_audio_path_dict.items()):
#             # 去掉 _mask/_switch 等后缀，保持和原逻辑一致
#             stem = _k
#             if '_mask' in stem and '_start' in stem and '_len' in stem:
#                 stem_clean = stem.split('_mask')[0]
#             elif '_switch' in stem:
#                 stem_clean = stem.split('_switch')[0]
#             else:
#                 stem_clean = stem

#              # 1) 拿到第一个说话人这段：test_test_ 和 _test_ 之间
#             assert 'test_test_' in stem_clean and '_test_' in stem_clean, stem_clean
#             after = stem_clean.split('test_test_', 1)[1]
#             first_seg = after.split('_test_', 1)[0]
#             # 例：
#             #   "OaGEM-Rms48_2368_2700_0"
#             #   "2_0aEezKvBE_24436_24668_0"
#             #   "_QdPW8JrYzQ_11577_11659_0"

#             parts = first_seg.split('_')
#             assert len(parts) >= 4, f"cannot parse chapter_uttid from {stem_clean}"

#             spk_idx = parts[-1]             # "0"
#             end     = parts[-2]
#             start   = parts[-3]
#             chapter_parts = parts[:-3]      # 可能是 ["OaGEM-Rms48"] / ["2","0aEezKvBE"] / ["","QdPW8JrYzQ"]
#             chapter = '_'.join(chapter_parts)  
#             # import pdb;pdb.set_trace()
#             ref_key = f"{chapter}_{start}_{end}"          # 和 ref_dict 里的 key 对应
#             _ref_path = ref_audio_path_dict.get(ref_key)
#             # import pdb;pdb.set_trace()
#             assert _ref_path is not None, f"ref not found for key {ref_key} {parts}"

#             _out_audio, _ = librosa.load(_out_path, sr=None)
#             _ref_audio, _ = librosa.load(_ref_path, sr=None)
#             min_len = min(_ref_audio.shape[-1], _out_audio.shape[-1])
#             _ref_audio = _ref_audio[:min_len]
#             _out_audio = _out_audio[:min_len]
#             audios = [_out_audio, _ref_audio]
#             inputs = feature_extractor(audios, sampling_rate = 16000,  padding=True, return_tensors="pt").to(device)
#             embeddings = model(**inputs).embeddings
#             embeddings = torch.nn.functional.normalize(embeddings, dim=-1).cpu()
#             similarity = cosine_sim(embeddings[0], embeddings[1]).item()
#             res.append({"name": Path(_out_path).stem ,"similarity": similarity})
#             if len(res) == 200:
#                 break
#     else:
#          ## Dataset
#         ref_audio_paths = glob.glob(op.join(args.ref_dir, f'*.{suffix}'))
#         ref_audio_path_dict = dict([(Path(p).stem, p) for p in ref_audio_paths])

#         out_audio_paths = sorted(glob.glob(op.join(args.test_dir, "*.wav")))
#         out_audio_paths = out_audio_paths[rank::args.num_proc]
#         out_audio_path_dict = dict([(Path(p).stem, p) for p in out_audio_paths])
#         print(f"Evaluation on len {len(out_audio_path_dict)} at rank {rank}")
#         res = []
#         for _k, _out_path in tqdm.tqdm(out_audio_path_dict.items(), desc=f"[rank {rank}]"):
#             if '_mask' in _k and '_start' in _k and '_len' in _k:
#                 _k = _k.split('_mask')[0]
#                 _ref_path = ref_audio_path_dict.get(_k)
#             elif '_switch' in _k:
#                 _k = _k.split('_switch')[0]
#                 # import pdb;pdb.set_trace()
#                 _ref_path = ref_audio_path_dict.get(_k)
#             else:
#                 _ref_path = ref_audio_path_dict.get(_k)
#             assert _ref_path is not None
#             _out_audio, _ = librosa.load(_out_path, sr=None)
#             _ref_audio, _ = librosa.load(_ref_path, sr=None)
#             min_len = min(_ref_audio.shape[-1], _out_audio.shape[-1])
#             _ref_audio = _ref_audio[:min_len]
#             _out_audio = _out_audio[:min_len]
#             audios = [_out_audio, _ref_audio]
#             inputs = feature_extractor(audios, sampling_rate = 16000,  padding=True, return_tensors="pt").to(device)
#             embeddings = model(**inputs).embeddings
#             embeddings = torch.nn.functional.normalize(embeddings, dim=-1).cpu()
#             similarity = cosine_sim(embeddings[0], embeddings[1]).item()
#             res.append({"name": Path(_out_path).stem ,"similarity": similarity})
#             if len(res) == 200:
#                 break

#     df = pd.DataFrame(res)
#     # print(df.describe())
#     # with open(str(Path(args.out_dir) / '.temp' / "wavlm_base_plus_sv_spksim.txt"), "w") as f:
#     #     print(f"WavLM Base Plus SV SpkSim:\n{df.describe()}", file = f)
#     df.to_csv(str(Path(args.out_dir) / '.temp' / f"wavlm_base_plus_sv_spksim_temp_{rank}.csv"))

#     pass


def run_eval(rank, args):
    suffix = args.ref_suffix
   
    ## Model
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(args.model)
    model = WavLMForXVector.from_pretrained(args.model)
    cosine_sim = torch.nn.CosineSimilarity(dim=-1)

    device = args.gpus[rank % len(args.gpus)]
    model.to(device)

    # 设定最小安全采样点数（防止 WavLM 卷积核过大报错）
    MIN_SAMPLES = 16000

    # YGD 特殊处理
    if 'ygd' in args.ref_dir.lower():
        ref_audio_paths = glob.glob(
            op.join(args.ref_dir, '**', f'*.{suffix}'),
            recursive=True
        )
        ref_audio_path_dict = {
            f"{Path(p).parent.name}_{Path(p).stem}": p
            for p in ref_audio_paths
        }

        out_audio_paths = sorted(glob.glob(op.join(args.test_dir, '*.wav')))
        # 【修复点 1】：YGD 分支也必须加上多进程分片，防止多进程冲突或重复计算
        out_audio_paths = out_audio_paths[rank::args.num_proc]
        
        out_audio_path_dict = {Path(p).stem: p for p in out_audio_paths}
        print(f"Evaluation on len {len(out_audio_path_dict)} at rank {rank}")

        res = []
        for _k, _out_path in tqdm.tqdm(out_audio_path_dict.items(), desc=f"[YGD rank {rank}]"):
            stem = _k
            if '_mask' in stem and '_start' in stem and '_len' in stem:
                stem_clean = stem.split('_mask')[0]
            elif '_switch' in stem:
                stem_clean = stem.split('_switch')[0]
            else:
                stem_clean = stem

            assert 'test_test_' in stem_clean and '_test_' in stem_clean, stem_clean
            after = stem_clean.split('test_test_', 1)[1]
            first_seg = after.split('_test_', 1)[0]

            parts = first_seg.split('_')
            assert len(parts) >= 4, f"cannot parse chapter_uttid from {stem_clean}"

            spk_idx = parts[-1]             
            end     = parts[-2]
            start   = parts[-3]
            chapter_parts = parts[:-3]      
            chapter = '_'.join(chapter_parts)  
            
            ref_key = f"{chapter}_{start}_{end}"          
            _ref_path = ref_audio_path_dict.get(ref_key)
            assert _ref_path is not None, f"ref not found for key {ref_key} {parts}"

            _out_audio, _ = librosa.load(_out_path, sr=None)
            _ref_audio, _ = librosa.load(_ref_path, sr=None)
            min_len = min(_ref_audio.shape[-1], _out_audio.shape[-1])
            _ref_audio = _ref_audio[:min_len]
            _out_audio = _out_audio[:min_len]

            # 短音频右侧零填充保护
            if _out_audio.shape[-1] < MIN_SAMPLES:
                _out_audio = np.pad(_out_audio, (0, MIN_SAMPLES - _out_audio.shape[-1]), 'constant')
            if _ref_audio.shape[-1] < MIN_SAMPLES:
                _ref_audio = np.pad(_ref_audio, (0, MIN_SAMPLES - _ref_audio.shape[-1]), 'constant')

            audios = [_out_audio, _ref_audio]
            inputs = feature_extractor(audios, sampling_rate = 16000,  padding=True, return_tensors="pt").to(device)
            embeddings = model(**inputs).embeddings
            embeddings = torch.nn.functional.normalize(embeddings, dim=-1).cpu()
            similarity = cosine_sim(embeddings[0], embeddings[1]).item()
            res.append({"name": Path(_out_path).stem ,"similarity": similarity})
            if args.limit and len(res) >= args.limit:
                break
    else:
        ## Dataset
        ref_audio_paths = glob.glob(op.join(args.ref_dir, f'*.{suffix}'))
        ref_audio_path_dict = dict([(Path(p).stem, p) for p in ref_audio_paths])

        out_audio_paths = sorted(glob.glob(op.join(args.test_dir, "*.wav")))
        out_audio_paths = out_audio_paths[rank::args.num_proc]
        out_audio_path_dict = dict([(Path(p).stem, p) for p in out_audio_paths])
        print(f"Evaluation on len {len(out_audio_path_dict)} at rank {rank}")
        
        res = []
        for _k, _out_path in tqdm.tqdm(out_audio_path_dict.items(), desc=f"[rank {rank}]"):
            if '_mask' in _k and '_start' in _k and '_len' in _k:
                _k = _k.split('_mask')[0]
                _ref_path = ref_audio_path_dict.get(_k)
            elif '_switch' in _k:
                _k = _k.split('_switch')[0]
                _ref_path = ref_audio_path_dict.get(_k)
            else:
                _ref_path = ref_audio_path_dict.get(_k)
            assert _ref_path is not None
            
            _out_audio, _ = librosa.load(_out_path, sr=None)
            _ref_audio, _ = librosa.load(_ref_path, sr=None)
            min_len = min(_ref_audio.shape[-1], _out_audio.shape[-1])
            _ref_audio = _ref_audio[:min_len]
            _out_audio = _out_audio[:min_len]

            # 短音频右侧零填充保护
            if _out_audio.shape[-1] < MIN_SAMPLES:
                _out_audio = np.pad(_out_audio, (0, MIN_SAMPLES - _out_audio.shape[-1]), 'constant')
            if _ref_audio.shape[-1] < MIN_SAMPLES:
                _ref_audio = np.pad(_ref_audio, (0, MIN_SAMPLES - _ref_audio.shape[-1]), 'constant')

            audios = [_out_audio, _ref_audio]
            inputs = feature_extractor(audios, sampling_rate = 16000,  padding=True, return_tensors="pt").to(device)
            embeddings = model(**inputs).embeddings
            embeddings = torch.nn.functional.normalize(embeddings, dim=-1).cpu()
            similarity = cosine_sim(embeddings[0], embeddings[1]).item()
            res.append({"name": Path(_out_path).stem ,"similarity": similarity})
            if args.limit and len(res) >= args.limit:
                break

    df = pd.DataFrame(res)
    
    # 【修复点 2】：保存 CSV 之前，必须先确保 .temp 目录存在！
    temp_dir = Path(args.out_dir) / '.temp'
    temp_dir.mkdir(parents=True, exist_ok=True)
    
    df.to_csv(str(temp_dir / f"wavlm_base_plus_sv_spksim_temp_{rank}.csv"), index=False)
    pass
if __name__ == "__main__":
    args = parse_args()
    main(args)