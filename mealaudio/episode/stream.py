"""Streaming reference implementation = the spec of the Kotlin MealEpisodeDetector (torch-free).

  window probability  p_i = sigmoid(intercept + sum_j coef_j * (x_j - mu_j) / sd_j)     (x_j: selected features)
  smoothing           ps_i = mean of the last `smooth_n` p values (fewer at the start)
  state machine       OFF -> ON  after `min_on` consecutive windows with ps >= on_thr  (start = first of them)
                      ON -> OFF  after `min_off` consecutive windows with ps <  off_thr (end = last window with ps >= off_thr)
  times (seconds from stream start): window i covers frames [i*stride_f, i*stride_f + win_f);
      centre_i = (i*stride_f + win_f/2) * frame_hop_s;   start = centre_first - stride_s/2;   end = centre_last + stride_s/2
"""
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from .features import n_windows, window_candidates


@dataclass
class Post:
    smooth_n: int = 3
    on_thr: float = 0.6
    off_thr: float = 0.4
    min_on: int = 2
    min_off: int = 3


def run_post(p: np.ndarray, post: Post, win_f: int, stride_f: int, hop_s: float):
    """p: raw window probabilities. Returns (events [(type, time_s)], on_mask (n,) retroactive per window)."""
    n = len(p)
    stride_s = stride_f * hop_s
    centre = lambda i: (i * stride_f + win_f / 2.0) * hop_s
    events: List[Tuple[str, float]] = []
    on = np.zeros(n, bool)
    state, pos_run, neg_run, start_idx, last_pos = False, 0, 0, -1, -1
    for i in range(n):
        ps = float(np.mean(p[max(0, i - post.smooth_n + 1): i + 1]))
        if not state:
            pos_run = pos_run + 1 if ps >= post.on_thr else 0
            if pos_run >= post.min_on:
                state, neg_run = True, 0
                start_idx, last_pos = i - (post.min_on - 1), i
                events.append(("start", centre(start_idx) - stride_s / 2))
        else:
            if ps >= post.off_thr:
                neg_run, last_pos = 0, i
            else:
                neg_run += 1
                if neg_run >= post.min_off:
                    state = False
                    pos_run = 0
                    events.append(("end", centre(last_pos) + stride_s / 2))
                    on[start_idx: last_pos + 1] = True
    if state:
        on[start_idx:] = True
    return events, on


def model_window_probs(series: np.ndarray, model: Dict, classes: List[str]) -> np.ndarray:
    """Raw window probabilities of an exported meal_model.json over a (frames, K) tag series."""
    hop, win_f = model["frame_hop_s"], int(round(model["window_s"] / model["frame_hop_s"]))
    stride_f = int(round(model["stride_s"] / model["frame_hop_s"]))
    feats = [(f["kind"], classes.index(f["class"])) for f in model["features"]]
    thr = np.array([model["thresholds"].get(c, 0.5) for c in classes], np.float32)
    mu = np.array([f["mu"] for f in model["features"]]); sd = np.array([f["sd"] for f in model["features"]])
    coef = np.array([f["coef"] for f in model["features"]])
    K = len(classes)
    off = {"frac": 0, "mean": K, "events": 2 * K}
    out = []
    for i in range(n_windows(len(series), win_f, stride_f)):
        c = window_candidates(series[i * stride_f: i * stride_f + win_f], thr, hop)
        x = np.array([c[off[k] + j] for k, j in feats])
        out.append(1.0 / (1.0 + np.exp(-(model["intercept"] + np.sum(coef * (x - mu) / sd)))))
    return np.array(out)


def run_model(series: np.ndarray, model: Dict, classes: List[str]):
    pr = model_window_probs(series, model, classes)
    hop = model["frame_hop_s"]
    win_f, stride_f = int(round(model["window_s"] / hop)), int(round(model["stride_s"] / hop))
    return pr, run_post(pr, Post(**model["post"]), win_f, stride_f, hop)
