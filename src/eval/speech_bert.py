#
# Wrapper for SpeechBert Score: https://github.com/Takaaki-Saeki/DiscreteSpeechMetrics 
#

import os 
import sys
import os.path as op
sys.path.append(os.path.abspath(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import pandas as pd
import glob,re
from pathlib import Path
import argparse
import tqdm
import librosa
print("Importing")
import sys
sys.path.append(os.environ.get('DISCRETE_SPEECH_METRICS', os.path.expanduser('~/DiscreteSpeechMetrics')))
try:
    from discrete_speech_metrics import SpeechBERTScore
except ImportError:  # optional dependency
    SpeechBERTScore = None
print("Finished Importing")


def parse_argss():
    p = argparse.ArgumentParser()
    # Model specific
    p.add_argument("--model", default='hubert-base')
    p.add_argument("--layer", default = 11)

    # Data specific
    p.add_argument('--test_dir', type = str, required=True, default=None)
    p.add_argument('--ref_dir', type = str, required=True, default= '')

    p.add_argument('--ref_suffix', type = str, default = 'wav')
    p.add_argument('--limit', type = int, default = 0, help='0 = all utterances')

    # Output specific
    p.add_argument('--out_dir',type=str,default=None, required=True, help = "the directory to put the log results into")

    return p.parse_args()

def main(args):
    if SpeechBERTScore is None:
        raise SystemExit(
            "discrete_speech_metrics not found; clone "
            "https://github.com/Takaaki-Saeki/DiscreteSpeechMetrics and set "
            "DISCRETE_SPEECH_METRICS=<path>")
    metrics = SpeechBERTScore(sr=16000,
                              model_type=args.model,
                              layer=args.layer,
                              use_gpu=True)
    
    suffix = args.ref_suffix

    # YGD 特殊处理
    if 'ygd' in args.ref_dir.lower():
        #递归扫 ref_dir 下所有 ref 音频：.../MEDgtjpycYg/16421_16613.wav
        ref_audio_paths = glob.glob(
            op.join(args.ref_dir, '**', f'*.{suffix}'),
            recursive=True
        )
        # key 形如 MEDgtjpycYg_16421_16613
        ref_audio_path_dict = {
            f"{Path(p).parent.name}_{Path(p).stem}": p
            for p in ref_audio_paths
        }

        # ref_audio_paths = glob.glob(os.path.join(args.ref_dir, f'*.{suffix}'))
        # ref_audio_path_dict = {Path(p).stem: p for p in ref_audio_paths}


        out_audio_paths = glob.glob(op.join(args.test_dir, '*.wav'))
        out_audio_path_dict = {Path(p).stem: p for p in out_audio_paths}
        print(f"Evaluation on len {len(out_audio_path_dict)}")

        # 从生成 wav 名里抽出 MEDgtjpycYg_16421_16613 这种 key
        # ygd_pattern = re.compile(r'([A-Za-z0-9]+_\d+_\d+)')
        # ygd_pattern = re.compile(r'test_test_([A-Za-z0-9_\-+]+_\d+_\d+)')
        res = []
        for _k, _out_path in tqdm.tqdm(out_audio_path_dict.items()):
            # 去掉 _mask/_switch 等后缀，保持和原逻辑一致
            stem = _k
            if '_mask' in stem and '_start' in stem and '_len' in stem:
                stem_clean = stem.split('_mask')[0]
            elif '_switch' in stem:
                stem_clean = stem.split('_switch')[0]
            else:
                stem_clean = stem

             # 1) 拿到第一个说话人这段：test_test_ 和 _test_ 之间
            assert 'test_test_' in stem_clean and '_test_' in stem_clean, stem_clean
            after = stem_clean.split('test_test_', 1)[1]
            first_seg = after.split('_test_', 1)[0]
            # 例：
            #   "OaGEM-Rms48_2368_2700_0"
            #   "2_0aEezKvBE_24436_24668_0"
            #   "_QdPW8JrYzQ_11577_11659_0"

            parts = first_seg.split('_')
            assert len(parts) >= 4, f"cannot parse chapter_uttid from {stem_clean}"

            spk_idx = parts[-1]             # "0"
            end     = parts[-2]
            start   = parts[-3]
            chapter_parts = parts[:-3]      # 可能是 ["OaGEM-Rms48"] / ["2","0aEezKvBE"] / ["","QdPW8JrYzQ"]
            chapter = '_'.join(chapter_parts)  
            ref_key = f"{chapter}_{start}_{end}"          # 和 ref_dict 里的 key 对应
            _ref_path = ref_audio_path_dict.get(ref_key)
            assert _ref_path is not None, f"ref not found for key {ref_key} {parts}"

            _out_audio, _ = librosa.load(_out_path, sr=None)
            _ref_audio, _ = librosa.load(_ref_path, sr=None)
            min_len = min(_ref_audio.shape[-1], _out_audio.shape[-1])
            _ref_audio = _ref_audio[:min_len]
            _out_audio = _out_audio[:min_len]

            precision, _, _ = metrics.score(_ref_audio, _out_audio)
            res.append({"name": Path(_out_path).stem, "precision": precision})

            if args.limit and len(res) >= args.limit:
                break
    
    else:
        ref_audio_paths = glob.glob(op.join(args.ref_dir, f'*.{suffix}'))
        ref_audio_path_dict = dict([(Path(p).stem, p) for p in ref_audio_paths])

        out_audio_paths = glob.glob(op.join(args.test_dir, "*.wav"))
        out_audio_path_dict = dict([(Path(p).stem, p) for p in out_audio_paths])
        print(f"Evaluation on len {len(out_audio_path_dict)}")
        res = []
        for _k, _out_path in tqdm.tqdm(out_audio_path_dict.items()):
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
            precision, _, _ = metrics.score(_ref_audio, _out_audio)
            res.append({"name": Path(_out_path).stem ,"precision": precision})
            
            if args.limit and len(res) >= args.limit:
                break
    
    df = pd.DataFrame(res)
    print(df.describe())
    with open(str(Path(args.out_dir) / "speech_bert.txt"), "w") as f:
        print(f"Speech Bert Score:\n{df.describe()}", file = f)
    df.to_csv(str(Path(args.out_dir) / "speech_bert_results.csv"))
if __name__ == "__main__":
    args = parse_argss()
    main(args)
    pass


