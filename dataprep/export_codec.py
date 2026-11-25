"""Encode a wav scp into FunCodec semantic tokens (one .npy per utterance).

Output layout (same convention as the training code expects)::

    <output>/<rank>/<utt_id>.npy     raw token matrices, written in parallel
    <output>/all.scp                 "<utt_id> <npy path>" for training
    <output>/all_shape.scp           "<utt_id> <num_frames>"

Usage::

    python dataprep/export_codec.py --scp-file data/.../s1.scp \
        --config $CODEC_CONFIG --model $CODEC_MODEL \
        --output data_prepared/funcodec/vox2_en/train --gpus cuda:0 cuda:1
"""
import argparse
import os
import re
from pathlib import Path

import librosa
import numpy as np
import torch
import torch.multiprocessing as mp
import tqdm
from funcodec.bin.codec_inference import Speech2Token


def read_scp(path):
    names, paths = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(" ")
            names.append(parts[0])
            paths.append(parts[-1])
    return names, paths


def write_lines(lines, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(line if line.endswith("\n") else line + "\n")


def match_files(pattern):
    base = os.path.basename(pattern)
    directory = os.path.dirname(pattern) or "."
    regex = re.compile(base)
    return [os.path.join(directory, f) for f in os.listdir(directory) if regex.fullmatch(f)]


def normalize(audio):
    peak = np.max(np.abs(audio))
    return audio * (1.0 / peak) if peak > 0 else audio


def _encode(rank, args):
    device = args.gpus[rank % len(args.gpus)]
    torch.cuda.set_device(torch.device(device))

    names, paths = read_scp(args.scp_file)
    names, paths = names[rank::args.num_proc], paths[rank::args.num_proc]
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    model = Speech2Token(config_file=args.config, model_file=args.model, device="cuda")
    model.eval()

    scp_lines, shape_lines = [], []
    with torch.no_grad():
        for name, path in tqdm.tqdm(list(zip(names, paths)), desc=f"[rank {rank}]"):
            wav_path = str(Path(args.base_path) / path) if args.base_path else path
            try:
                audio, sr = librosa.load(wav_path, sr=args.sample_rate)
            except Exception as exc:  # noqa: BLE001
                print(f"cannot load {wav_path}: {exc}")
                continue
            if sr != args.sample_rate:
                print(f"skipping {wav_path}: sample rate {sr}")
                continue
            if args.normalize:
                audio = normalize(audio)
            wav = torch.from_numpy(audio).cuda().unsqueeze(0).unsqueeze(0)

            # [1, 1, T] -> [T, num_quantizers]
            codes = model(wav, run_mod="encode")[0][0].permute(1, 2, 0).squeeze(0)
            if args.base_path:
                save_path = out / "utt" / Path(path).parent / (Path(wav_path).stem + ".npy")
            else:
                save_path = out / str(rank) / (Path(wav_path).stem + ".npy")
            save_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(save_path, codes.cpu().numpy())
            scp_lines.append(f"{name} {save_path}\n")
            shape_lines.append(f"{name} {codes.size(0)}\n")

    write_lines(scp_lines, str(out / f"{rank}.scp"))
    write_lines(shape_lines, str(out / f"{rank}_shape.scp"))


def merge_scp(output):
    out = Path(output)
    scp_all, shape_all = [], []
    for scp in match_files(str(out / "[0-9]*.scp")):
        for name, path in zip(*read_scp(scp)):
            scp_all.append(f"{name} {path}\n")
    for scp in match_files(str(out / "[0-9]*_shape.scp")):
        with open(scp, encoding="utf-8") as f:
            shape_all.extend(f.readlines())
    write_lines(scp_all, str(out / "all.scp"))
    write_lines(shape_all, str(out / "all_shape.scp"))
    print(f"wrote {out / 'all.scp'} ({len(scp_all)} utterances)")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scp-file", required=True, help="scp of the audio to encode")
    p.add_argument("--output", required=True, help="output directory")
    p.add_argument("--config", required=True, help="FunCodec config.yaml")
    p.add_argument("--model", required=True, help="FunCodec model.pth")
    p.add_argument("--base-path", default=None,
                   help="prefix prepended to the paths in the scp")
    p.add_argument("--normalize", action="store_true", help="peak-normalise each wav first")
    p.add_argument("--sample-rate", type=int, default=16000)
    p.add_argument("--num-proc", type=int, default=1)
    p.add_argument("--gpus", nargs="+", default=["cuda:0"])
    args = p.parse_args()

    args.scp_file = str(Path(args.scp_file).absolute())
    args.output = str(Path(args.output).absolute())
    os.makedirs(args.output, exist_ok=True)

    if args.num_proc == 1:
        _encode(0, args)
    else:
        mp.spawn(_encode, args=(args,), nprocs=args.num_proc, join=True)
    merge_scp(args.output)


if __name__ == "__main__":
    main()
