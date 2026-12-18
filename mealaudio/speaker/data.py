import csv
import glob
import os
import random
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

from ..common.audio import Augmenter, NoiseBank, audio_info, fix_length, load_audio, mix_at_snr, peak_normalize

Seg = Tuple[float, float, str]
FR = 0.01


# ------------------------------------------------------------------ RTTM
def read_rttm(path: str) -> List[Seg]:
    segs = []
    with open(path) as f:
        for l in f:
            p = l.split()
            if len(p) >= 8 and p[0] == "SPEAKER":
                s, d = float(p[3]), float(p[4])
                segs.append((s, s + d, p[7]))
    return sorted(segs)


def write_rttm(path: str, session: str, segs: List[Seg]):
    with open(path, "w") as f:
        for s, e, spk in sorted(segs):
            if e - s > 0:
                f.write(f"SPEAKER {session} 1 {s:.3f} {e - s:.3f} <NA> <NA> {spk} <NA> <NA>\n")


def single_speaker_runs(segs: List[Seg], min_dur: float) -> Dict[str, List[Tuple[float, float]]]:
    """Per speaker: time runs where that speaker is the ONLY active one (clean training targets)."""
    if not segs:
        return {}
    T = max(e for _, e, _ in segs)
    n = int(np.ceil(T / FR)) + 1
    spks = sorted({s for _, _, s in segs})
    A = np.zeros((len(spks), n), dtype=np.int8)
    for s, e, spk in segs:
        A[spks.index(spk), int(s / FR): int(np.ceil(e / FR))] = 1
    only = A.sum(0) == 1
    runs = {}
    for i, spk in enumerate(spks):
        m = np.concatenate([[0], (A[i].astype(bool) & only).astype(np.int8), [0]])
        d = np.diff(m)
        st, en = np.where(d == 1)[0], np.where(d == -1)[0]
        runs[spk] = [(a * FR, b * FR) for a, b in zip(st, en) if (b - a) * FR >= min_dur]
    return {k: v for k, v in runs.items() if v}


def read_sessions_csv(path: str) -> List[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))   # columns: session_id, group_id, audio_path, rttm_path, split


# ------------------------------------------------------------------ datasets
class _Base(Dataset):
    def __init__(self, sr, crop_s, aug_cfg, noise_list, babble_prob, train=True):
        self.sr, self.crop_s, self.train = sr, crop_s, train
        self.n = int(sr * crop_s)
        self.aug = Augmenter(aug_cfg or {}, sr, NoiseBank(noise_list, sr)) if train else None
        self.babble_prob = babble_prob if train else 0.0

    def finish(self, wav: torch.Tensor, other_fn=None):
        wav = fix_length(wav, self.n, random_crop=True, pad_mode="tile")
        if self.train:
            if other_fn is not None and random.random() < self.babble_prob:   # competing speaker at low level
                wav = mix_at_snr(wav, fix_length(other_fn(), self.n, pad_mode="tile"), random.uniform(5, 20))
            wav = self.aug(wav)
        return peak_normalize(wav, 0.95)


class VoxCelebDataset(_Base):
    """VoxCeleb1 dev. `list_csv` columns: path,speaker (see prepare_voxceleb). Utterances are 16 kHz -> resampled."""

    def __init__(self, list_csv, sr=32000, crop_s=3.0, aug_cfg=None, noise_list=None, babble_prob=0.2, train=True):
        super().__init__(sr, crop_s, aug_cfg, noise_list, babble_prob, train)
        with open(list_csv, newline="") as f:
            rows = list(csv.DictReader(f))
        self.paths = [r["path"] for r in rows]
        self.spk_names = sorted({r["speaker"] for r in rows})
        s2i = {s: i for i, s in enumerate(self.spk_names)}
        self.labels = [s2i[r["speaker"]] for r in rows]

    def __len__(self):
        return len(self.paths)

    def _load(self, i):
        n, fsr = audio_info(self.paths[i])
        dur = n / fsr
        st = random.uniform(0, max(0.0, dur - self.crop_s)) if self.train else 0.0
        return load_audio(self.paths[i], self.sr, st, self.crop_s)

    def __getitem__(self, i):
        w = self._load(i)
        return self.finish(w, lambda: self._load(random.randrange(len(self.paths)))), self.labels[i]


class SessionDataset(_Base):
    """Clean single-speaker runs from RTTM-annotated single-channel meeting/dinner recordings
    (NOTSOFAR1 / DiPCo). Speaker class = '<group_id>::<speaker>' (group = meeting/session, so identities from
    different sessions are never merged by accident). `epoch_len` = samples per epoch (runs are sampled by duration)."""

    def __init__(self, sessions_csv, splits, sr=32000, crop_s=3.0, min_run_s=1.5, epoch_len=20000,
                 aug_cfg=None, noise_list=None, babble_prob=0.0, train=True, holdout_groups=None):
        super().__init__(sr, crop_s, aug_cfg, noise_list, babble_prob, train)
        self.items, spk = [], {}
        for r in read_sessions_csv(sessions_csv):
            if splits and r["split"] not in splits:
                continue
            if holdout_groups and r["group_id"] in holdout_groups:
                continue   # kept aside for threshold tuning / validation
            runs = single_speaker_runs(read_rttm(r["rttm_path"]), min_run_s)
            for s, rr in runs.items():
                key = f"{r['group_id']}::{s}"
                spk.setdefault(key, len(spk))
                for a, b in rr:
                    self.items.append((r["audio_path"], a, b, spk[key]))
        self.spk_names = sorted(spk, key=spk.get)
        self.epoch_len = epoch_len
        d = np.array([b - a for _, a, b, _ in self.items])
        self.p = d / d.sum() if len(d) else d
        self.labels = [it[3] for it in self.items]

    def __len__(self):
        return self.epoch_len if self.train else len(self.items)

    def _load(self, it):
        path, a, b, _ = it
        dur = min(self.crop_s, b - a)
        st = random.uniform(a, b - dur) if self.train else a
        return load_audio(path, self.sr, st, dur)

    def __getitem__(self, i):
        #print(f"DEBUG: Loaded {len(self.items)} items into the dataset.")
        #assert len(self.items) > 0, "Dataset `self.items` is empty! Check your jsonl paths or filtering logic."
        it = self.items[np.random.choice(len(self.items), p=self.p)] if self.train else self.items[i]
        other = lambda: self._load(self.items[random.randrange(len(self.items))])
        return self.finish(self._load(it), other), it[3]


class MultiSource(Dataset):
    """Concatenates sources with disjoint speaker-id ranges and draws from them with given weights."""

    def __init__(self, datasets: List[Dataset], weights: List[float], epoch_len: int):
        self.ds, self.w, self.epoch_len = datasets, np.array(weights, float) / sum(weights), epoch_len
        self.offsets = np.cumsum([0] + [len(d.spk_names) for d in datasets])[:-1]
        self.n_speakers = int(sum(len(d.spk_names) for d in datasets))
        self.spk_names = [f"{i}:{n}" for i, d in enumerate(datasets) for n in d.spk_names]

    def __len__(self):
        return self.epoch_len

    def __getitem__(self, _):
        k = np.random.choice(len(self.ds), p=self.w)
        d = self.ds[k]
        x, y = d[random.randrange(len(d))]   # SessionDataset (train mode) ignores the index and samples runs itself
        return x, int(y + self.offsets[k])
