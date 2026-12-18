"""Overlap detection: RTTM-derived labels, dataset, full-session inference and metrics."""
import math
import random
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio.functional as AF
from sklearn.metrics import average_precision_score, precision_recall_curve
from torch.utils.data import Dataset

from ..common.audio import Augmenter, NoiseBank, audio_info, fix_length, load_audio, peak_normalize
from .data import read_rttm, read_sessions_csv

FR = 100          # label grid: 10 ms
OUT_FPS = 25      # head output rate (backbone stride 4)


def activity_masks(segs, dur_s: float):
    """(speech, overlap) boolean arrays on the 10 ms grid. Overlap = >= 2 DIFFERENT speakers active
    (a speaker overlapping with their own earlier utterance does not count)."""
    n = int(math.ceil(dur_s * FR)) + 1
    spks = sorted({s for _, _, s in segs})
    act = np.zeros((max(len(spks), 1), n), bool)
    for s, e, k in segs:
        act[spks.index(k), int(s * FR): min(n, int(math.ceil(e * FR)))] = True
    cnt = act.sum(0)
    return cnt >= 1, cnt >= 2


def mask_runs(m: np.ndarray, min_len_s: float):
    d = np.diff(np.concatenate([[0], m.astype(np.int8), [0]]))
    return [(a / FR, b / FR) for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0]) if (b - a) / FR >= min_len_s]


def load_sessions(csvs: List[str], splits=None, groups=None, exclude_groups=None, max_s=None):
    out = []
    for c in csvs:
        for r in read_sessions_csv(c):
            if splits and r["split"] not in splits:
                continue
            if groups is not None and r["group_id"] not in groups:
                continue
            if exclude_groups and r["group_id"] in exclude_groups:
                continue
            n, fsr = audio_info(r["audio_path"])
            dur = n / fsr if max_s is None else min(n / fsr, max_s)
            segs = [(s, min(e, dur), k) for s, e, k in read_rttm(r["rttm_path"]) if s < dur]
            speech, ov = activity_masks(segs, dur)
            out.append({**r, "dur": dur, "speech": speech, "ov": ov, "runs": mask_runs(ov, 0.2)})
    return out


class OverlapDataset(Dataset):
    """3.2 s crops from single-channel sessions; `p_ov` of the crops are centred on a known overlap region
    (overlap is rare). Target = per-10 ms overlap indicator. NOTE: no extra-speaker babble is mixed in here
    (it would create unlabelled overlap); the noise bank must hold NON-speech clips."""

    def __init__(self, sessions: List[dict], sr=16000, crop_s=3.2, p_ov=0.5, epoch_len=20000, aug_cfg=None,
                 noise_list=None, dataset_weights=None):
        self.s, self.sr, self.crop, self.p_ov, self.epoch_len = sessions, sr, crop_s, p_ov, epoch_len
        self.n = int(sr * crop_s)
        self.aug = Augmenter(aug_cfg or {}, sr, NoiseBank(noise_list, sr))
        #self.w_dur = [x["dur"] for x in sessions]
        self.with_ov = [x for x in sessions if x["runs"]]
        #self.w_ov = [sum(b - a for a, b in x["runs"]) for x in self.with_ov]
        dw = dataset_weights or {}
        pre = lambda x: x["session_id"].split("_")[0]
        self.w_dur = [x["dur"] * dw.get(pre(x), 1.0) for x in sessions]
        self.w_ov = [sum(b - a for a, b in x["runs"]) * dw.get(pre(x), 1.0) for x in self.with_ov]

    def __len__(self):
        return self.epoch_len

    def __getitem__(self, _):
        if self.with_ov and random.random() < self.p_ov:
            x = random.choices(self.with_ov, self.w_ov)[0]
            a, b = random.choices(x["runs"], [r[1] - r[0] for r in x["runs"]])[0]
            t0 = random.uniform(a, b) - random.uniform(0.3, self.crop - 0.3)
        else:
            x = random.choices(self.s, self.w_dur)[0]
            t0 = random.uniform(0, max(x["dur"] - self.crop, 0.0))
        t0 = min(max(0.0, t0), max(x["dur"] - self.crop, 0.0))
        wav = fix_length(load_audio(x["audio_path"], self.sr, t0, self.crop), self.n, random_crop=False)
        L = int(self.crop * FR)
        i0 = int(round(t0 * FR))
        y = np.zeros(L, np.float32)
        seg = x["ov"][i0: i0 + L]
        y[: len(seg)] = seg
        return peak_normalize(self.aug(wav), 0.95), torch.from_numpy(y)


# ------------------------------------------------------------------ inference on whole sessions
@torch.no_grad()
def predict_overlap(bb, head, wav: torch.Tensor, in_sr: int = 16000, win_s: float = 3.2, hop_s: float = 1.6,
                    dev: str = "cpu", batch: int = 32) -> np.ndarray:
    """Overlap probability per 40 ms frame (25 fps grid) for a whole recording. Windows of win_s slide by hop_s;
    only the central hop_s of every window is kept (the signal is zero-padded so the centres tile the timeline)."""
    assert abs(hop_s * OUT_FPS - round(hop_s * OUT_FPS)) < 1e-6 and abs((win_s - hop_s) / 2 * OUT_FPS - round((win_s - hop_s) / 2 * OUT_FPS)) < 1e-6, \
        "choose win/hop so that hop and (win-hop)/2 are whole numbers of 40 ms frames (defaults 3.2/1.6 are)"
    N, W, H = wav.numel(), int(win_s * in_sr), int(hop_s * in_sr)
    pad = int((win_s - hop_s) / 2 * in_sr)
    n_win = max(1, int(math.ceil(N / H)))
    need = (n_win - 1) * H + W
    x = F.pad(wav, (pad, max(need - pad - N, 0)))
    j0, hf = int(round((win_s - hop_s) / 2 * OUT_FPS)), int(round(hop_s * OUT_FPS))
    probs = []
    for i in range(0, n_win, batch):
        xb = torch.stack([x[k * H: k * H + W] for k in range(i, min(n_win, i + batch))]).to(dev)
        xb = AF.resample(xb, in_sr, bb.sr) if in_sr != bb.sr else xb
        o = bb(xb, taps=head.tap_ids)
        p = torch.sigmoid(head(o["maps"]).float())              # (B, T)
        probs.append(p[:, j0: j0 + hf].reshape(-1).cpu())
    return torch.cat(probs).numpy()[: int(math.ceil(N / in_sr * OUT_FPS))]


def to_grid(mask100: np.ndarray, n25: int) -> np.ndarray:
    m = np.zeros(n25 * 4, bool)
    k = min(len(mask100), n25 * 4)
    m[:k] = mask100[:k]
    return m.reshape(n25, 4).mean(1) >= 0.5


def session_arrays(sess: dict, bb, head, win_s, hop_s, dev, in_sr=16000):
    wav = load_audio(sess["audio_path"], in_sr, 0.0, sess["dur"])
    p = predict_overlap(bb, head, wav, in_sr, win_s, hop_s, dev)
    return p, to_grid(sess["ov"], len(p)), to_grid(sess["speech"], len(p))


# ------------------------------------------------------------------ metrics
def _prf(y, pred):
    tp = (pred & y).sum()
    P, R = tp / max(pred.sum(), 1), tp / max(y.sum(), 1)
    return {"precision": float(P), "recall": float(R), "F1": float(2 * P * R / max(P + R, 1e-9))}


def pick_threshold(p, y, mode="f1", recall=0.8) -> float:
    pr, rc, th = precision_recall_curve(y, p)
    if mode == "recall":
        ok = np.where(rc[:-1] >= recall)[0]
        return float(th[ok[-1]]) if len(ok) else float(th[0])
    f = 2 * pr * rc / np.maximum(pr + rc, 1e-9)
    return float(th[int(np.argmax(f[:-1]))])


def overlap_metrics(P, Y, S, thr: float) -> Dict:
    out = {}
    for name, m in (("all_frames", np.ones_like(Y, bool)), ("speech_frames", S)):
        p, y = P[m], Y[m]
        if y.sum() == 0:
            continue
        out[name] = {"AP": float(average_precision_score(y, p)), "overlap_rate": float(y.mean()),
                     "threshold": thr, **_prf(y, p >= thr)}
    return out


def load_overlap(ckpt_path: str, dev: str = "cpu"):
    from ..common.backbone import Backbone
    from .overlap_model import OverlapHead
    ck = torch.load(ckpt_path, map_location="cpu")
    M = ck["model"]
    bb = Backbone(M["backbone"], sr=M["sr"], n_mels=M["n_mels"]).to(dev)
    head = OverlapHead({int(k): v for k, v in ck["tap_dims"].items()}, M["c"]).to(dev).eval()
    head.load_state_dict(ck["head"])
    return bb, head
