"""Teacher-forced probe: force ground-truth codec up to the true switch frame and
inspect the model's prediction at the switch frame (and at +-1 frame, to detect
an off-by-one alignment between generated step and codec index)."""
import json, os
import numpy as np
import torch

CTX = {}
RECORDS = []


def set_ctx(stem, switch_frame):
    CTX['stem'] = stem
    CTX['k'] = switch_frame


def _load_gt(codec_dir, stem):
    return torch.from_numpy(np.asarray(np.load(os.path.join(codec_dir, 'test', stem + '.npy')))).long()


def install(model, codec_dir, out_path=None):
    def decode_tf(text, text_lengths, visual_sync, max_length=150, sampling=False,
                  beam_size=1, continual=None):
        device = text.device
        k, stem = CTX.get('k'), CTX.get('stem')
        if k is None or stem is None or k + 1 >= max_length:
            return torch.zeros(1, 0, model.predict_nq, dtype=torch.int64, device=device)
        gt = _load_gt(codec_dir, stem).to(device)
        if gt.dim() == 3:
            gt = gt[0]
        gt = gt[:, :model.predict_nq]
        L = gt.shape[0]

        sos_eos_emb = model.lm_embedding(torch.tensor([[model.sos_eos]], dtype=torch.int64, device=device))
        task_id_emb = model.lm_embedding(torch.tensor([[model.task_id]], dtype=torch.int64, device=device))
        prompt = torch.cat([sos_eos_emb, text, task_id_emb], dim=1)

        out_tokens = []
        hits = {d: 0 for d in (-1, 0, 1)}
        cnt = 0
        frames = {}
        for i in range(max_length):
            if len(out_tokens) > 0:
                codec_prompt = torch.tensor([out_tokens], dtype=torch.int64, device=device)
                codec_lengths = torch.tensor([len(out_tokens)], dtype=torch.int64, device=device)
                seq, _ = model.build_llm_io_inference(text, text_lengths, codec_prompt, codec_lengths,
                                                      visual_sync, need_targets=False)
            else:
                seq, _ = model.build_llm_io_inference(text, text_lengths, None, None,
                                                      visual_sync, need_targets=False)
            pred, _ = model.codec_lm.score(seq[0], None, prompt[0])
            pred = pred.reshape(model.predict_nq, -1)

            if i < k and i < L:
                am = int(pred[0].argmax().item())
                cnt += 1
                for d in (-1, 0, 1):
                    j = i + d
                    if 0 <= j < L:
                        hits[d] += int(am == int(gt[j, 0]))

            if k - 5 <= i <= k + 5:
                probs = pred[0].float().softmax(0)
                order = torch.argsort(probs, descending=True)
                rank = int((order == 1025).nonzero()[0].item())
                frames[i - k] = dict(p_sws=float(probs[1025].item()), rank=rank,
                                     argmax=int(order[0].item()))

            if i < k:
                row = [int(gt[i, q]) for q in range(model.predict_nq)] if i < L else [0] * model.predict_nq
            else:
                row = [int(model.sampling_ids(pred[q], False, 1)[0].item()) for q in range(model.predict_nq)]
            out_tokens.append(row)
            if i >= k + 1:
                break

        rec = dict(stem=stem, k=k, frames=frames,
                   acc={str(d): (hits[d] / cnt if cnt else None) for d in hits}, n_before=cnt)
        RECORDS.append(rec)
        if out_path:
            with open(out_path, 'a') as f:
                f.write(json.dumps(rec) + '\n')
        return torch.tensor([out_tokens], dtype=torch.int64, device=device)

    if os.environ.get("SWS_ATTN_NOVIS", "0") == "1":
        orig_vs = model.visual_sync_encode
        def vs_wrap(*a, **kw):
            out = orig_vs(*a, **kw)
            return torch.zeros_like(out)
        model.visual_sync_encode = vs_wrap
    model.decode_codec_visual_cue = decode_tf
    return model
