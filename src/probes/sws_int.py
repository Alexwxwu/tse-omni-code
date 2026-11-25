"""Runtime interventions for the self-enrollment ablation (no repo edits).

SWS_PROBE_INT=zero_vis   : zero the frame-level visual tokens (fusion path off)
SWS_PROBE_INT=mismatch   : replace the self-enrolled history tokens with a
                           fixed foreign speaker (SWS_PROBE_FOREIGN_NPY)
SWS_PROBE_INT=none       : no-op (default)

Only build_llm_io_inference is wrapped, so the model weights and the decoder
are untouched; with SWS_PROBE_INT unset the behaviour is bit-identical.
"""
import os
import numpy as np
import torch

MODE = os.environ.get("SWS_PROBE_INT", "none").strip().lower()
_FOREIGN = {"tok": None}

NAMES = ["text", "text_lengths", "codec", "codec_lengths", "visual_sync", "need_targets"]


def _load_foreign():
    p = os.environ.get("SWS_PROBE_FOREIGN_NPY", "")
    if not p:
        return None
    t = np.load(p)
    t = torch.as_tensor(np.asarray(t)).long()
    if t.dim() == 3:
        t = t.squeeze(0)
    if t.dim() == 1:
        t = t[:, None]
    if t.shape[1] < 2:                      # need first n_q=2 RVQ layers
        t = t.repeat(1, 2)[:, :2]
    # guard: keep ids inside the codebook (1025 = eos/switch sentinel)
    t = t.clamp(0, 1024)
    print(f"[sws_int] foreign tokens {tuple(t.shape)} from {os.path.basename(p)}")
    return t


def install(model, tag="unknown"):
    if MODE not in ("zero_vis", "mismatch"):
        print(f"[sws_int] mode={MODE} -> no-op")
        return
    if MODE == "mismatch":
        _FOREIGN["tok"] = _load_foreign()
        if _FOREIGN["tok"] is None:
            raise SystemExit("mismatch needs SWS_PROBE_FOREIGN_NPY")

    orig = model.build_llm_io_inference

    def patched(*args, **kwargs):
        d = dict(zip(NAMES[: len(args)], args))
        d.update(kwargs)

        if MODE == "zero_vis" and d.get("visual_sync") is not None:
            d["visual_sync"] = torch.zeros_like(d["visual_sync"])

        if MODE == "mismatch" and d.get("codec") is not None:
            c = d["codec"]
            f = _FOREIGN["tok"].to(c.device)
            L = c.shape[1]
            rep = int(L // max(1, f.shape[0])) + 1
            d["codec"] = f.repeat(rep, 1)[:L].unsqueeze(0).to(c.dtype)

        return orig(**d)

    model.build_llm_io_inference = patched
    print(f"[sws_int] installed mode={MODE} tag={tag}")
