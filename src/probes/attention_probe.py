"""Attention-mass probe around the switch point.

Teacher-forces the ground-truth codec up to k+W frames, runs one forward pass and
records, for every query position inside the generated-token segment, how much
attention mass goes to
    cue   : the enrolment visual tokens (visual_aux)
    sep   : the separator embedding
    mix   : the mixture audio tokens
    task  : the task-id embedding
    hist  : the previously generated codec tokens (visual already fused in)
"""
import json, os
import numpy as np
import torch

CTX = {}


def set_ctx(stem, switch_time, w=None):
    if w is None:
        w = int(os.environ.get('SWS_ATTN_W', '30'))
    CTX['stem'] = stem
    CTX['gt'] = switch_time
    CTX['k'] = int(switch_time * 25)
    CTX['W'] = w
    CTX['lens'] = {}


def _load_gt(codec_dir, stem):
    return torch.from_numpy(np.asarray(np.load(os.path.join(codec_dir, 'test', stem + '.npy')))).long()


def install(model, codec_dir, out_path=None):
    # record the lengths of the two halves of the prompt
    orig_va = model.visual_aux_encode
    orig_enc = model.encode
    counter = {'enc': 0}

    def va_wrap(*a, **kw):
        out = orig_va(*a, **kw)
        CTX['lens']['va'] = int(out.shape[1])
        return out

    def enc_wrap(*a, **kw):
        out = orig_enc(*a, **kw)
        if counter['enc'] == 0:
            CTX['lens']['mix'] = int(out[0].shape[1])
        counter['enc'] += 1
        return out

    if os.environ.get("SWS_ATTN_NOVIS", "0") == "1":
        orig_vs = model.visual_sync_encode
        def vs_wrap(*a, **kw):
            out = orig_vs(*a, **kw)
            return torch.zeros_like(out)
        model.visual_sync_encode = vs_wrap
    model.visual_aux_encode = va_wrap
    model.encode = enc_wrap

    def decode_attn(text, text_lengths, visual_sync, max_length=150, sampling=False,
                    beam_size=1, continual=None):
        device = text.device
        k = CTX['k']
        W = CTX.get('W', 6)
        stem = CTX['stem']
        counter['enc'] = 0
        gt = _load_gt(codec_dir, stem).to(device)
        if gt.dim() == 3:
            gt = gt[0]
        gt = gt[:, :model.predict_nq]
        L = min(gt.shape[0], k + W)
        codec_prompt = gt[:L].unsqueeze(0)
        codec_lengths = torch.tensor([L], dtype=torch.int64, device=device)

        sos_eos_emb = model.lm_embedding(torch.tensor([[model.sos_eos]], dtype=torch.int64, device=device))
        task_id_emb = model.lm_embedding(torch.tensor([[model.task_id]], dtype=torch.int64, device=device))
        prompt = torch.cat([sos_eos_emb, text, task_id_emb], dim=1)

        seq, _ = model.build_llm_io_inference(text, text_lengths, codec_prompt, codec_lengths,
                                              visual_sync, need_targets=False)
        T = seq.shape[1]

        caps = []
        with torch.no_grad():
            model.codec_lm.score(seq[0], None, prompt[0])
        for layer in model.codec_lm.encoder.encoders:
            a = getattr(layer.self_attn, 'attn', None)
            caps.append(a.detach().float().cpu() if a is not None else None)

        mx = CTX['lens'].get('mix')
        if mx is None:
            return torch.zeros(1, 0, model.predict_nq, dtype=torch.int64, device=device)
        # text_outs = [visual_aux, sep, mix]; visual_aux is interpolated/padded to
        # the length of the reference mel, which equals the mixture mel length.
        va = mx
        text_len = va + 1 + mx
        hist_start = 2 + text_len
        n_hist = T - hist_start
        if n_hist <= 0:
            return torch.zeros(1, 0, model.predict_nq, dtype=torch.int64, device=device)

        groups = {
            'cue':  list(range(1, 1 + va)),
            'sep':  [1 + va],
            'mix':  list(range(2 + va, 2 + va + mx)),
            'task': [1 + text_len],
            'hist': list(range(hist_start, T)),
        }
        rec = dict(stem=stem, k=k, L=L, T=T, va=va, mix=mx, n_hist=n_hist, layers=[])
        for li, att in enumerate(caps):
            if att is None or att.dim() != 4:
                continue
            att = att[0].mean(0)          # mean over heads -> [Tq, Tk]
            qs = range(hist_start, T)
            rows = []
            for q in qs:
                a = att[q]
                tot = float(a.sum().item()) + 1e-9
                row = {}
                for g, idx in groups.items():
                    row[g] = float(a[idx].sum().item()) / tot if idx else 0.0
                row['r'] = q - (hist_start + k)   # relative to the switch frame
                rows.append(row)
            rec['layers'].append(rows)
        if os.environ.get('SWS_ATTN_DUMP', '0') == '1' and caps:
            import numpy as _np
            sel = [a for a in caps[-2:] if a is not None and a.dim() == 4]
            if sel:
                m = torch.stack([a[0].mean(0) for a in sel]).mean(0).numpy().astype('float16')
                d = os.environ.get('SWS_ATTN_DUMP_DIR', '/tmp/attn_mats')
                os.makedirs(d, exist_ok=True)
                _np.savez_compressed(os.path.join(d, stem + '.npz'),
                                     att=m, k=k, T=T, mx=mx, text_len=text_len,
                                     hist_start=hist_start, L=L)
        if out_path:
            with open(out_path, 'a') as f:
                f.write(json.dumps(rec) + '\n')
        return torch.tensor([[[0, 0]]], dtype=torch.int64, device=device)

    model.decode_codec_visual_cue = decode_attn
    return model
