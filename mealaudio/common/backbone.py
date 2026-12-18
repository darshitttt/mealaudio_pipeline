"""Frozen EfficientAT MobileNetV3 backbone (+ its log-mel front end) with feature-map taps.

Default feature-map layout for strides (2,2,2,2) at 100 mel frames/s:
    stride 4  -> features idx 3   (24ch * 32 mel bins, 25 fps)
    stride 8  -> features idx 6   (40ch * 16 mel bins, 12.5 fps)
    stride 16 -> features idx 12  (112ch * 8 bins, 6.25 fps)
    final     -> features idx 16  (960ch * 4 bins, ~3.1 fps)   <- tag head input
The indices are discovered programmatically (`find_stride_taps`) so other widths/strides work too.
"""
import math
from typing import Dict, Iterable, Optional

import torch
import torch.nn as nn

from ..third_party.efficientat.model import get_model
from ..third_party.efficientat.preprocess import AugmentMelSTFT


def name_to_width(name: str) -> float:
    return int(name[2:4]) / 10.0  # 'mn10_as' -> 1.0, 'mn05_as' -> 0.5, 'mn40_as' -> 4.0


class Backbone(nn.Module):
    def __init__(self, name: str = "mn10_as", sr: int = 32000, n_mels: int = 128, win_length: int = 800,
                 hop: int = 320, strides=(2, 2, 2, 2), mel_aug: bool = False, freqm: int = 0, timem: int = 0):
        super().__init__()
        self.name, self.sr, self.n_mels, self.hop = name, sr, n_mels, hop
        net = get_model(width_mult=name_to_width(name), pretrained_name=name, head_type="mlp",
                        strides=tuple(strides), input_dim_f=n_mels)
        self.features = net.features
        self.pretrained_classifier = net.classifier  # kept only to warm-start the tag head
        self.mel = AugmentMelSTFT(n_mels=n_mels, sr=sr, win_length=win_length, hopsize=hop, freqm=freqm,
                                  timem=timem, fmin=0.0, fmax=sr // 2 - 1000,  # 15 kHz @ 32 kHz, as in pretraining
                                  fmin_aug_range=10 if mel_aug else 1,
                                  fmax_aug_range=2000 if mel_aug else 1)
        self.out_channels = self.features[-1][0].out_channels if hasattr(self.features[-1][0], "out_channels") else 960
        for p in self.parameters():
            p.requires_grad = False
        self.eval()
        self.stride_taps = self.find_stride_taps()

    def train(self, mode: bool = True):  # always eval: BN statistics stay frozen
        return super().train(False)

    @torch.no_grad()
    def find_stride_taps(self, secs: float = 4.0) -> Dict[int, int]:
        """Return {time_stride: index of the LAST features layer with that stride}."""
        x = torch.zeros(1, 1, self.n_mels, int(secs * self.sr / self.hop) + 1)
        T0, taps = x.shape[-1], {}
        for i, layer in enumerate(self.features):
            x = layer(x)
            s = int(2 ** round(math.log2(T0 / x.shape[-1])))
            taps[s] = i
        return taps

    @torch.no_grad()
    def forward(self, wave: torch.Tensor, taps: Optional[Iterable[int]] = None, return_mel: bool = False):
        """wave: (B, N) at self.sr. taps: iterable of features-layer indices to return (None -> final map only).
        Runs the network only as far as needed. Returns dict {'mel', 'maps': {idx: (B,C,F,T)}, 'final'}."""
        mel = self.mel(wave)                       # (B, n_mels, T)
        x = mel.unsqueeze(1)
        want = set(taps) if taps is not None else set()
        last = len(self.features) - 1
        stop = last if (taps is None or last in want) else max(want)
        maps = {}
        for i, layer in enumerate(self.features):
            x = layer(x)
            if i in want:
                maps[i] = x
            if i == stop:
                break
        out = {"maps": maps, "final": x if stop == last else None}
        if return_mel:
            out["mel"] = mel
        return out
