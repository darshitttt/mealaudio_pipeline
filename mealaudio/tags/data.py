import random
from typing import List

import numpy as np
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

from ..common.io import read_jsonl  # noqa: F401  (re-exported for older imports)
from ..common.audio import Augmenter, NoiseBank, audio_info, fix_length, load_audio, mix_at_snr, peak_normalize

FRAME_RATE = 100  # frame-level targets are built on the 10 ms mel grid; the trainer pools them to the head's grid


class TagDataset(Dataset):
    """Returns (wave[N], clip_target[K], frame_target[K,T100], frame_mask[]).

    * clip target: union of the labels of the file (weak) or of events overlapping the crop (if event times exist)
    * frame target/mask: only for files with event times (mask=1), otherwise zeros with mask=0
    * waveform mixup (union of labels) simulates concurrent activities, e.g. eating while the TV runs
    """

    def __init__(self, records: List[dict], n_classes: int, sr: int = 32000, clip_s: float = 10.0,
                 train: bool = True, aug_cfg: dict = None, noise_list: str = None, mix_prob: float = 0.0,
                 min_overlap_s: float = 0.25):
        self.r, self.K, self.sr, self.clip_s, self.train = records, n_classes, sr, clip_s, train
        self.n = int(sr * clip_s)
        self.mix_prob, self.min_overlap = mix_prob, min_overlap_s
        self.aug = Augmenter(aug_cfg or {}, sr, NoiseBank(noise_list, sr)) if train else None

    def __len__(self):
        return len(self.r)

    def _one(self, rec: dict):
        T = int(self.clip_s * FRAME_RATE)
        try:
            total_s = rec["dur"] or audio_info(rec["path"])[0] / audio_info(rec["path"])[1] - rec["start"]
        except Exception:
            total_s = self.clip_s
        off = 0.0
        if total_s > self.clip_s:  # random crop; prefer a crop that contains an annotated event
            hi = total_s - self.clip_s
            off = random.uniform(0, hi) if self.train else 0.0
            if self.train and rec["events"] and random.random() < 0.7:
                ev = random.choice(rec["events"])
                lo_ = max(0.0, ev["offset"] - self.clip_s + self.min_overlap)
                hi_ = min(hi, ev["onset"] - self.min_overlap)
                if hi_ >= lo_:
                    off = random.uniform(lo_, hi_)
        wav = load_audio(rec["path"], self.sr, rec["start"] + off, self.clip_s)
        wav = fix_length(wav, self.n, random_crop=self.train)
        y = torch.zeros(self.K)
        ft = torch.zeros(self.K, T)
        fm = torch.tensor(0.0)
        if rec["events"]:
            fm = torch.tensor(1.0)
            for ev in rec["events"]:
                a, b = ev["onset"] - off, ev["offset"] - off
                if min(b, self.clip_s) - max(a, 0.0) >= min(self.min_overlap, ev["offset"] - ev["onset"]):
                    y[ev["label"]] = 1.0
                    ft[ev["label"], max(0, int(a * FRAME_RATE)): max(0, min(T, int(np.ceil(b * FRAME_RATE))))] = 1.0
        else:
            for l in rec["labels"]:
                y[l] = 1.0
        return wav, y, ft, fm

    def __getitem__(self, i):
        wav, y, ft, fm = self._one(self.r[i])
        if self.train:
            if random.random() < self.mix_prob:
                w2, y2, ft2, fm2 = self._one(random.choice(self.r))
                wav = mix_at_snr(wav, w2, random.uniform(-3, 12))
                y = torch.maximum(y, y2)
                if fm > 0 and fm2 > 0:
                    ft = torch.maximum(ft, ft2)
                else:
                    ft, fm = torch.zeros_like(ft), torch.tensor(0.0)
            wav = self.aug(wav)
        return peak_normalize(wav, 0.95), y, ft, fm


def class_balanced_sampler(records: List[dict], n_classes: int, power: float = 0.5) -> WeightedRandomSampler:
    """Weight each clip by its rarest positive class (inverse frequency ** power); negatives get weight 1/median."""
    freq = np.ones(n_classes)
    for r in records:
        for l in r["labels"]:
            freq[l] += 1
    w_cls = (freq.max() / freq) ** power
    w = np.array([max((w_cls[l] for l in r["labels"]), default=np.median(w_cls) * 0.5) for r in records])
    return WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), num_samples=len(records), replacement=True)
