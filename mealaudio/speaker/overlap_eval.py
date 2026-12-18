"""Evaluate the overlap detector (frame level, 40 ms grid) and pick its operating threshold.

  python -m mealaudio.speaker.overlap_eval --ckpt runs/overlap_mn10/best.pt \
     --sessions data/speaker/dipco/sessions.csv data/speaker/notsofar/sessions.csv \
     --tune_groups <held-out ids>  (or --tune_split dev)  --eval_split eval  [--mode f1|recall --recall 0.8]
"""
import argparse
import json
import os
from collections import defaultdict

import numpy as np
import torch

from .overlap import load_overlap, load_sessions, overlap_metrics, pick_threshold, session_arrays


def collect(sessions, bb, head, a, dev):
    arr = [session_arrays(s, bb, head, a.win_s, a.hop_s, dev) for s in sessions]
    return arr


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--sessions", nargs="+", required=True)
    ap.add_argument("--tune_split", default=None)
    ap.add_argument("--tune_groups", nargs="*", default=None)
    ap.add_argument("--eval_split", required=True)
    ap.add_argument("--mode", choices=["f1", "recall"], default="f1")
    ap.add_argument("--recall", type=float, default=0.8)
    ap.add_argument("--win_s", type=float, default=3.2)
    ap.add_argument("--hop_s", type=float, default=1.6)
    ap.add_argument("--max_s", type=float, default=None)
    a = ap.parse_args(argv)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    bb, head = load_overlap(a.ckpt, dev)

    if a.tune_groups:
        tune = load_sessions(a.sessions, None, groups=set(a.tune_groups), max_s=a.max_s)
    else:
        tune = load_sessions(a.sessions, [a.tune_split], max_s=a.max_s)
    arr = collect(tune, bb, head, a, dev)
    P, Y = np.concatenate([x[0] for x in arr]), np.concatenate([x[1] for x in arr])
    thr = pick_threshold(P, Y, a.mode, a.recall)
    print(f"threshold {thr:.3f} (mode={a.mode}) tuned on {len(tune)} sessions:", json.dumps(overlap_metrics(P, Y, np.ones_like(Y), thr)["all_frames"]))

    ev = load_sessions(a.sessions, [a.eval_split], max_s=a.max_s)
    arr = collect(ev, bb, head, a, dev)
    res = {"threshold": thr, "overall": overlap_metrics(np.concatenate([x[0] for x in arr]), np.concatenate([x[1] for x in arr]),
                                                        np.concatenate([x[2] for x in arr]), thr)}
    by = defaultdict(list)
    for s, x in zip(ev, arr):
        by[s["session_id"].split("_")[0]].append(x)
    for k, xs in by.items():
        Y = np.concatenate([x[1] for x in xs])
        if Y.any():
            res[k] = overlap_metrics(np.concatenate([x[0] for x in xs]), Y, np.concatenate([x[2] for x in xs]), thr)
    print(json.dumps(res, indent=1))
    json.dump({"threshold": thr, "mode": a.mode, "win_s": a.win_s, "hop_s": a.hop_s},
              open(os.path.join(os.path.dirname(a.ckpt), "overlap_gate.json"), "w"))


if __name__ == "__main__":
    main()
