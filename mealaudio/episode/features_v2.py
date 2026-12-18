"""Richer window representations for the episode classifier (torch-free).

Per analysis window P (win_f frames x K classes of per-second probabilities):
  extended summaries (8 per class): mean, median, p90, std, max, frac (share of frames >= class threshold), events (rising edges
                                    per minute), run (longest run above threshold as a fraction of the window)
  raw series: P mean-pooled to `steps` time steps -> (K, steps), the input of the 1D-CNN
Both can be restricted to a chosen subset of classes (e.g. the 7-10 most relevant ones).
"""
from typing import List, Sequence

import numpy as np

from ..common.labels import is_meal, read_labels, segment_frames
from .series import series_index

EXT = ("mean", "median", "p90", "std", "max", "frac", "events", "run")


def ext_names(classes: Sequence[str]) -> List[str]:
    return [f"{k}::{c}" for k in EXT for c in classes]


def window_ext(P: np.ndarray, thr: np.ndarray, hop_s: float) -> np.ndarray:
    P = np.asarray(P, np.float32)
    B = P >= np.asarray(thr, np.float32)[None, :]
    wf, K = P.shape
    cur, best = np.zeros(K), np.zeros(K)
    for t in range(wf):
        cur = (cur + 1) * B[t]
        best = np.maximum(best, cur)
    rise = B[0].astype(np.int64) + (B[1:] & ~B[:-1]).sum(0)
    return np.concatenate([P.mean(0), np.median(P, 0), np.percentile(P, 90, axis=0), P.std(0), P.max(0), B.mean(0),
                           rise / (wf * hop_s / 60.0), best / wf]).astype(np.float64)


def window_raw(P: np.ndarray, steps: int) -> np.ndarray:
    edges = np.linspace(0, len(P), steps + 1).astype(int)
    return np.stack([P[a:max(b, a + 1)].mean(0) for a, b in zip(edges[:-1], edges[1:])], axis=1).astype(np.float32)   # (K, steps)


def build(labels_csv, series_dir, sel_idx, thr, win_f, stride_f, hop_s, steps):
    """-> X_ext (n, 8*Ksel), X_raw (n, Ksel, steps), y, groups, rows [{path,label,group,subtype,a,b}] (a:b = window range of the row)."""
    idx = series_index(series_dir)
    Xe, Xr, y, grp, rows = [], [], [], [], []
    for r in read_labels(labels_csv):
        if r["audio_path"] not in idx:
            print(f"[skip] no series for {r['audio_path']}"); continue
        S = np.load(idx[r["audio_path"]])[:, sel_idx]
        fs, fe = segment_frames(r, hop_s, len(S))
        s = S[fs:fe]
        n = 0 if len(s) < win_f else 1 + (len(s) - win_f) // stride_f
        if n == 0:
            print(f"[skip] {r['audio_path']} [{fs}:{fe}] shorter than one window"); continue
        lab = is_meal(r["label"])
        t = np.asarray(thr)[sel_idx]
        rows.append({"path": r["audio_path"], "label": lab, "group": r.get("group") or r["audio_path"], "subtype": r.get("subtype") or "",
                     "a": len(y), "b": len(y) + n})
        for i in range(n):
            P = s[i * stride_f: i * stride_f + win_f]
            Xe.append(window_ext(P, t, hop_s)); Xr.append(window_raw(P, steps))
        y += [lab] * n; grp += [rows[-1]["group"]] * n
    assert y, "no usable recordings"
    return np.stack(Xe), np.stack(Xr), np.array(y), np.array(grp), rows
