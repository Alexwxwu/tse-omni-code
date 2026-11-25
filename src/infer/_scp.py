"""Helpers to join the per-file scp lists used by the inference entries."""
import os

from utils.utils import get_source_list


def join_scps(mix_scp, ref_scp, visual_scp=None, extra_fn=None):
    """Join mix / enrolment / visual scp lists by utterance id.

    Returns a list of rows ``[mix, ref, (visual), (extra)]``.  Utterances with a
    missing entry are skipped with a warning instead of crashing the run.
    """
    ids, mixes = get_source_list(mix_scp, ret_name=True)
    rids, refs = get_source_list(ref_scp, ret_name=True)
    ref_map = dict(zip(rids, refs))

    vis_map = {}
    if visual_scp:
        vids, vpaths = get_source_list(visual_scp, ret_name=True)
        vis_map = dict(zip(vids, vpaths))

    rows = []
    for uid, mix in zip(ids, mixes):
        ref = ref_map.get(uid)
        vis = vis_map.get(uid) if visual_scp else None
        if ref is None or (visual_scp and vis is None):
            print(f"[scp] {uid}: missing reference or visual entry, skipped")
            continue
        row = [mix, ref] + ([vis] if visual_scp else [])
        if extra_fn is not None:
            row.append(extra_fn(uid, mix, vis))
        rows.append(row)
    if not rows:
        raise SystemExit(f"no usable utterances for {mix_scp} (check ids/refs)")
    return rows
