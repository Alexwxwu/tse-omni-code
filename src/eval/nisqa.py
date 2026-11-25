"""NISQA MOS wrapper.

NISQA is distributed as a separate repository (https://github.com/gabrielmittag/NISQA)
and has no stable python API across versions, so we drive its command line
``predict.py`` and normalise the resulting CSV to ``<out-dir>/nisqa.csv``
(column ``mos_pred``).
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--test-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--nisqa-dir", default=os.environ.get("NISQA_DIR", "NISQA"))
    p.add_argument("--model", default=None,
                   help="path to nisqa_tts.tar / nisqa.tar (default: <nisqa-dir>/weights/nisqa.tar)")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()

    predict = os.path.join(args.nisqa_dir, "predict.py")
    if not os.path.isfile(predict):
        raise SystemExit(f"NISQA predict.py not found under {args.nisqa_dir}")
    model = args.model or os.path.join(args.nisqa_dir, "weights", "nisqa.tar")

    os.makedirs(args.out_dir, exist_ok=True)
    tmp_out = os.path.join(args.out_dir, "nisqa_raw")
    os.makedirs(tmp_out, exist_ok=True)
    cmd = [sys.executable, predict, "--mode", "predict_dir",
           "--pretrained_model", model, "--data_dir", args.test_dir,
           "--output_dir", tmp_out, "--trunc_len", "3", "--bs", "1",
           "--device", args.device, "--csv_file", "nisqa_files.csv",
           "--csv_deg", "nisqa_deg.csv"]
    print("$ " + " ".join(cmd))
    subprocess.run(cmd, check=True)

    produced = glob.glob(os.path.join(tmp_out, "*_files.csv"))
    if not produced:
        raise SystemExit(f"no NISQA output csv under {tmp_out}")
    shutil.copyfile(produced[0], os.path.join(args.out_dir, "nisqa.csv"))
    print(f"wrote {os.path.join(args.out_dir, 'nisqa.csv')}")


if __name__ == "__main__":
    main()
