"""Evaluate an EXPORTED tags graph on a tag manifest, the way the phone runs it: per-class AP / mAP from deployment-style
sliding windows, fp32 vs int8 side by side. Works for EfficientAT tags-only exports (mel input) and E-PANNs exports
(waveform input), so all tag models are compared with ONE protocol.

  python -m mealaudio.export.eval_onnx --export_dir exports/tags_mn10 --precision both --manifest data/tags_v2/eval.jsonl
  # (re)calibrate per-class thresholds on the VALIDATION manifest (never on eval) and store them in deploy_config.json:
  python -m mealaudio.export.eval_onnx --export_dir exports/tags_epanns --precision fp32 --manifest data/tags_v2/val.jsonl --calibrate

Clip score = mean of the two highest window probabilities (windows of window_s every --hop_s), the same aggregation as
tags.evaluate / onnx_runner. Audio is read torch-free and NOT peak-normalised (as on the phone), so numbers can differ
slightly from `onnx_runner tags`, which reuses the training dataset loader.
Manifest label indices must refer to the same class list as deploy_config.json (checked against <manifest_dir>/classes.json).
EfficientAT exports already carry thresholds tuned on val during training; --calibrate overwrites them.
"""
import argparse
import json
import os

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve

from ..common.audio_np import load_segment, sliding_windows
from ..common.io import read_jsonl
from .runtime import TagGraph, load_deploy_config


def best_f1_threshold(p, y):
    pr, rc, th = precision_recall_curve(y, p)
    f = 2 * pr * rc / np.maximum(pr + rc, 1e-9)
    return float(th[int(np.argmax(f[:-1]))]) if len(th) else 0.5


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--export_dir", required=True)
    ap.add_argument("--precision", choices=["fp32", "int8", "both"], default="both")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--clip_s", type=float, default=10.0)
    ap.add_argument("--window_s", type=float, default=None, help="default: deploy_config window_s")
    ap.add_argument("--hop_s", type=float, default=1.5)
    ap.add_argument("--max_clips", type=int, default=None)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--calibrate", action="store_true", help="write best-F1 thresholds (from fp32, else int8) into deploy_config.json")
    ap.add_argument("--out_json", default=None, help="also write the per-class AP table here")
    a = ap.parse_args(argv)
    cfgp = os.path.join(a.export_dir, "deploy_config.json")
    cfg = load_deploy_config(a.export_dir)
    names, sr, win_s = cfg["tag_classes"], cfg["sample_rate"], a.window_s or cfg["window_s"]
    cj = os.path.join(os.path.dirname(a.manifest), "classes.json")
    if os.path.exists(cj):
        assert [c["name"] for c in json.load(open(cj))] == names, "manifest classes.json differs from deploy_config tag_classes"
    precs = ["fp32", "int8"] if a.precision == "both" else [a.precision]
    precs = [p for p in precs if os.path.exists(os.path.join(a.export_dir, f"tags_{p}.onnx"))]
    assert precs, f"no tags_<precision>.onnx in {a.export_dir}"
    graphs = {p: TagGraph(a.export_dir, p, a.threads) for p in precs}

    recs = read_jsonl(a.manifest)[: a.max_clips]
    K, P, Y = len(names), {p: [] for p in precs}, []
    for i, r in enumerate(recs):
        x = load_segment(r["path"], sr, r.get("start") or 0.0, min(r["dur"], a.clip_s) if r.get("dur") else a.clip_s)
        W = sliding_windows(x, int(win_s * sr), int(a.hop_s * sr))
        y = np.zeros(K); y[r["labels"]] = 1; Y.append(y)
        for p in precs:
            pr = graphs[p].window_probs(W)
            P[p].append(np.sort(pr, axis=0)[::-1][:2].mean(0))
        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{len(recs)} clips")
    Y = np.stack(Y)
    ap_by = {}
    for p in precs:
        Pp = np.stack(P[p])
        ap_by[p] = {n: float(average_precision_score(Y[:, k], Pp[:, k])) for k, n in enumerate(names) if 0 < Y[:, k].sum() < len(Y)}
    print(f"{len(recs)} clips, window {win_s:g} s / hop {a.hop_s:g} s, clip score = mean of top-2 windows")
    print("class".ljust(40) + "".join(p.rjust(9) for p in precs) + ("   delta" if len(precs) == 2 else ""))
    for n in ap_by[precs[0]]:
        row = n[:38].ljust(40) + "".join(f"{ap_by[p][n]:9.3f}" for p in precs)
        if len(precs) == 2:
            row += f"{ap_by['int8'][n] - ap_by['fp32'][n]:+9.3f}"
        print(row)
    mAP = {p: float(np.mean(list(ap_by[p].values()))) for p in precs}
    print("mAP".ljust(40) + "".join(f"{mAP[p]:9.4f}" for p in precs)
          + (f"{mAP['int8'] - mAP['fp32']:+9.4f}" if len(precs) == 2 else ""))
    if a.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(a.out_json)), exist_ok=True)
        json.dump({"manifest": a.manifest, "n_clips": len(recs), "window_s": win_s, "hop_s": a.hop_s, "mAP": mAP, "AP": ap_by},
                  open(a.out_json, "w"), indent=1)
    if a.calibrate:
        Pc = np.stack(P[precs[0]])
        thr = [best_f1_threshold(Pc[:, k], Y[:, k]) if 0 < Y[:, k].sum() < len(Y) else 0.5 for k in range(K)]
        cfg["tag_thresholds_calibrated_on_2s_windows"] = thr       # key name kept for compatibility with the app and the episode classifier
        json.dump(cfg, open(cfgp, "w"), indent=1)
        print("thresholds written to", cfgp, {n: round(t, 2) for n, t in zip(names, thr)})


if __name__ == "__main__":
    main()
