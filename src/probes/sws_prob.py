"""Posterior-peak SWS detector probe.

Replaces the decoder with one that records, at every generated step, the model's
posterior mass on the SWS token (id 1025).  Detection = argmax over time of that
posterior; this is an explicit detector reading the model's belief rather than a
by-product of stochastic sampling.
"""
import json, os
import torch

CTX = {}
OUT = {'path': None}


def set_out(path):
    OUT['path'] = path


def install(model, model_tag):
    def decode_prob(text, text_lengths, visual_sync, max_length=150, sampling=False,
                    beam_size=1, continual=None):
        device = text.device
        sos_eos_emb = model.lm_embedding(torch.tensor([[model.sos_eos]], dtype=torch.int64, device=device))
        task_id_emb = model.lm_embedding(torch.tensor([[model.task_id]], dtype=torch.int64, device=device))
        prompt = torch.cat([sos_eos_emb, text, task_id_emb], dim=1)
        out_tokens = []
        p_sws = []
        for i in range(max_length):
            if len(out_tokens) > 0:
                codec_prompt = torch.tensor([out_tokens], dtype=torch.int64, device=device)
                codec_lengths = torch.tensor([len(out_tokens)], dtype=torch.int64, device=device)
                if torch.any(codec_prompt[:, -1] == (model.codebook_size + model.sos_eos)):
                    break
                seq, _ = model.build_llm_io_inference(text, text_lengths, codec_prompt, codec_lengths,
                                                      visual_sync, need_targets=False)
            else:
                seq, _ = model.build_llm_io_inference(text, text_lengths, None, None,
                                                      visual_sync, need_targets=False)
            pred, _ = model.codec_lm.score(seq[0], None, prompt[0])
            pred = pred.reshape(model.predict_nq, -1)
            probs = pred.float().softmax(-1)
            p_sws.append(float(probs[:, 1025].max().item()))
            row = [int(model.sampling_ids(pred[q], sampling, beam_size)[0].item()) for q in range(model.predict_nq)]
            out_tokens.append(row)
        rec = dict(stem=CTX.get('stem'), switch_time=CTX.get('gt'), model=model_tag, p_sws=p_sws)
        if OUT['path']:
            with open(OUT['path'], 'a') as f:
                f.write(json.dumps(rec) + '\n')
        return torch.tensor([out_tokens], dtype=torch.int64, device=device)

    model.decode_codec_visual_cue = decode_prob
    return model
