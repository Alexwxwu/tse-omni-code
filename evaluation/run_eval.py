#!/usr/bin/env python
"""Run the TSE-Omni objective metrics on a directory of generated wavs.

Every metric is an independent script under ``src/eval``; this runner only
dispatches them, captures their logs and aggregates the numbers into
``<out-dir>/summary.json`` (plus a readable ``summary.md``).

Example
-------
python evaluation/run_eval.py \
    --wav-dir   outputs/switch-20260101/wavs \
    --ref-dir   /path/to/clean/s1 \
    --ref-text  /path/to/test_transcripts.txt \
    --out-dir   outputs/switch-20260101/eval \
    --metrics   dnsmos,wer,wavlm,wespeaker
"""
import argparse
import json
import os
import re
import subprocess
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(REPO_ROOT, "src")

# metric -> (module, required python packages)
METRICS = {
    "dnsmos": ("eval.dnsmos", ["onnxruntime", "librosa", "pandas", "soundfile"]),
    "nisqa": ("eval.nisqa", ["torch", "librosa"]),
    "wer": ("eval.wer", ["whisper", "jiwer"]),
    "speechbert": ("eval.speech_bert", ["discrete_speech_metrics", "librosa"]),
    "wavlm": ("eval.wavlm_base_plus_sv_spksim_eval", ["transformers", "librosa"]),
    "wespeaker": ("eval.wespeaker_eval", ["wespeaker"]),
}


# Optional toolkits that are plain source checkouts rather than pip packages.
for _env in ("DISCRETE_SPEECH_METRICS", "NISQA_DIR"):
    _path = os.environ.get(_env)
    if _path and os.path.isdir(_path) and _path not in sys.path:
        sys.path.insert(0, _path)


def have(pkg: str) -> bool:
    try:
        __import__(pkg)
        return True
    except Exception:
        return False


def run(cmd, log_path):
    print("\n$ " + " ".join(cmd))
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as log:
        log.write("$ " + " ".join(cmd) + "\n")
        log.flush()
        proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        print(f"  -> FAILED (see {log_path})")
    return proc.returncode == 0


def metric_args(name, a):
    """Return the command list for one metric."""
    py = sys.executable
    module = ["-m", METRICS[name][0]]
    if name == "dnsmos":
        return [py, *module, "-t", a.wav_dir, "-o", os.path.join(a.out_dir, "dnsmos.csv"),
                "--model_dir", a.dnsmos_dir, "-p"]
    if name == "wer":
        if not a.ref_text:
            raise ValueError("--ref-text is required for the WER metric")
        return [py, *module, "-t", a.wav_dir, "-r", a.ref_text,
                "-o", os.path.join(a.out_dir, "whisper_transcripts.txt"),
                "-m", a.whisper_model, "--num_proc", str(a.num_proc),
                "--gpus", *a.gpus]
    if name == "speechbert":
        return [py, *module, "--test_dir", a.wav_dir, "--ref_dir", a.ref_dir,
                "--out_dir", a.out_dir, "--limit", str(a.limit)]
    if name == "wavlm":
        return [py, *module, "--test_dir", a.wav_dir, "--ref_dir", a.ref_dir,
                "--out_dir", a.out_dir, "--gpus", *a.gpus,
                "--num_proc", str(a.num_proc), "--limit", str(a.limit)]
    if name == "wespeaker":
        return [py, *module, "-t", a.wav_dir, "-r", a.ref_dir,
                "-o", os.path.join(a.out_dir, "wespeaker_sim.csv"),
                "-l", a.wespeaker_language, "-d", "0"]
    if name == "nisqa":
        return [py, *module, "--test-dir", a.wav_dir, "--out-dir", a.out_dir,
                "--nisqa-dir", a.nisqa_dir, "--limit", str(a.limit)]
    raise ValueError(name)


def read_mean_csv(path, column):
    if not os.path.isfile(path):
        return None
    import csv
    vals = []
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                vals.append(float(row[column]))
            except (KeyError, TypeError, ValueError):
                pass
    return sum(vals) / len(vals) if vals else None


def collect(a, ran):
    """Parse whatever each metric wrote and return {metric: score}."""
    scores = {}
    if "dnsmos" in ran:
        path = os.path.join(a.out_dir, "dnsmos.log")
        if os.path.isfile(path):
            text = open(path, encoding="utf-8").read()
            sig = re.search(r"SIG:([\d.]+)", text)
            bak = re.search(r"BAK:([\d.]+)", text)
            ovrl = re.search(r"OVRL:([\d.]+)", text)
            if sig:
                scores["dnsmos_sig"] = float(sig.group(1))
                scores["dnsmos_bak"] = float(bak.group(1))
                scores["dnsmos_ovrl"] = float(ovrl.group(1))
    if "wer" in ran:
        path = os.path.join(a.out_dir, "wer.txt")
        if os.path.isfile(path):
            m = re.search(r"average wer:\s*([\d.]+)", open(path, encoding="utf-8").read())
            if m:
                scores["wer"] = float(m.group(1))
    if "speechbert" in ran:
        v = read_mean_csv(os.path.join(a.out_dir, "speech_bert_results.csv"), "precision")
        if v is not None:
            scores["speechbert"] = v
    if "wavlm" in ran:
        v = read_mean_csv(os.path.join(a.out_dir, "wavlm_base_plus_sv_spksim.csv"), "similarity")
        if v is not None:
            scores["wavlm_sim"] = v
    if "wespeaker" in ran:
        v = read_mean_csv(os.path.join(a.out_dir, "wespeaker_sim.csv"), "sim")
        if v is not None:
            scores["wespeaker_sim"] = v
    if "nisqa" in ran:
        v = read_mean_csv(os.path.join(a.out_dir, "nisqa.csv"), "mos_pred")
        if v is not None:
            scores["nisqa"] = v
    return scores


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--wav-dir", required=True, help="directory of generated *.wav")
    p.add_argument("--ref-dir", default=None, help="directory of clean reference wavs")
    p.add_argument("--ref-text", default=None,
                   help="transcript file 'name.wav| text' used for WER")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--metrics", default="dnsmos,wer,wavlm,wespeaker",
                   help=f"comma separated subset of {sorted(METRICS)}")
    p.add_argument("--gpus", nargs="+", default=["cuda:0"])
    p.add_argument("--num-proc", type=int, default=1)
    p.add_argument("--limit", type=int, default=0, help="max utterances per metric (0 = all)")
    p.add_argument("--whisper-model", default="base")
    p.add_argument("--dnsmos-dir", default=os.environ.get("DNSMOS_DIR", "DNSMOS"))
    p.add_argument("--nisqa-dir", default=os.environ.get("NISQA_DIR", "NISQA"))
    p.add_argument("--wespeaker-language", default="english")
    p.add_argument("--skip-missing", action="store_true", default=True,
                   help="skip metrics whose python packages are not installed")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = SRC_DIR + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    wanted = [m.strip() for m in args.metrics.split(",") if m.strip()]
    unknown = [m for m in wanted if m not in METRICS]
    if unknown:
        raise SystemExit(f"unknown metrics: {unknown}; choose from {sorted(METRICS)}")

    ran = []
    for name in wanted:
        missing = [pkg for pkg in METRICS[name][1] if not have(pkg)]
        if missing:
            msg = f"[skip] {name}: missing python packages {missing}"
            print(msg)
            with open(os.path.join(args.out_dir, "run.log"), "a", encoding="utf-8") as f:
                f.write(msg + "\n")
            continue
        if name in ("wavlm", "wespeaker", "speechbert") and not args.ref_dir:
            print(f"[skip] {name}: --ref-dir not given")
            continue
        try:
            cmd = metric_args(name, args)
        except ValueError as exc:
            print(f"[skip] {name}: {exc}")
            continue
        ok = run(cmd, os.path.join(args.out_dir, "run.log"))
        if ok:
            ran.append(name)

    scores = collect(args, ran)
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"wav_dir": args.wav_dir, "ref_dir": args.ref_dir,
                   "metrics_run": ran, "scores": scores}, f, indent=2)
    lines = ["# Evaluation summary", "", f"- wav dir: `{args.wav_dir}`",
             f"- ref dir: `{args.ref_dir}`", "",
             "| metric | value |", "| --- | --- |"]
    for k, v in scores.items():
        lines.append(f"| {k} | {v:.4f} |")
    report = "\n".join(lines) + "\n"
    with open(os.path.join(args.out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write(report)
    print("\n" + report)
    print(f"results written to {args.out_dir}")


if __name__ == "__main__":
    main()
