"""Episode-level features computed from the per-second tag probabilities (torch-free; mirrored 1:1 in Kotlin).

A *frame* is one tag window (3 s long, one every `frame_hop_s` = 1 s). An *analysis window* is `win_f` consecutive frames
(default 180 s), evaluated every `stride_f` frames (default 60 s). For every class k and window:

  frac::<class>    fraction of frames with p >= thr_k
  mean::<class>    mean probability
  events::<class>  rising edges of (p >= thr_k) per minute (a detection that is on in the first frame counts as one)

thr_k are the per-class detection thresholds of the deployed tag model (deploy_config.json).
"""
from typing import List, Sequence, Tuple

import numpy as np

KINDS = ("frac", "mean", "events")


def feat_name(kind: str, cls: str) -> str:
    return f"{kind}::{cls}"


def parse_feat(name: str) -> Tuple[str, str]:
    kind, cls = name.split("::", 1)
    assert kind in KINDS, name
    return kind, cls


def candidate_names(classes: Sequence[str]) -> List[str]:
    return [feat_name(k, c) for k in KINDS for c in classes]


def window_candidates(P: np.ndarray, thr: np.ndarray, frame_hop_s: float) -> np.ndarray:
    """P: (win_f, K) float32 probabilities of one analysis window -> (3*K,) in candidate_names() order."""
    P = np.asarray(P, np.float32)
    B = P >= np.asarray(thr, np.float32)[None, :]
    win_f = P.shape[0]
    frac = B.mean(0)
    mean = P.astype(np.float64).mean(0)
    rise = B[0].astype(np.int64) + (B[1:] & ~B[:-1]).sum(0)
    events = rise / (win_f * frame_hop_s / 60.0)
    return np.concatenate([frac, mean, events]).astype(np.float64)


def n_windows(n_frames: int, win_f: int, stride_f: int) -> int:
    return 0 if n_frames < win_f else 1 + (n_frames - win_f) // stride_f


def series_windows(series: np.ndarray, thr: np.ndarray, win_f: int, stride_f: int, frame_hop_s: float,
                   frame_start: int = 0, frame_end: int = None) -> np.ndarray:
    """All analysis windows of series[frame_start:frame_end] -> (n_windows, 3*K) candidate matrix."""
    s = series[frame_start: frame_end]
    n = n_windows(len(s), win_f, stride_f)
    if n == 0:
        return np.zeros((0, 3 * series.shape[1]))
    return np.stack([window_candidates(s[i * stride_f: i * stride_f + win_f], thr, frame_hop_s) for i in range(n)])
