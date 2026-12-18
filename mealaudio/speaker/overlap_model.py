"""Binary overlapped-speech detector (frame level, 25 fps) on the frozen backbone's stride-4 / stride-8 maps.

Same taps as the speaker branch -> it rides on the SAME backbone pass on device (no extra backbone cost).
    taps (B,C,F',T') --flatten--> 1x1 proj --> (upsample to the finest tap) --concat--> 3x dilated Conv1d (k=5; d=1,2,4)
    --> 1x1 --> one logit per 40 ms frame            (~0.45 M params at c=128; receptive field ~1.1 s)
"""
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class OverlapHead(nn.Module):
    def __init__(self, tap_dims: Dict[int, int], c: int = 128, k: int = 5, dilations=(1, 2, 4)):
        super().__init__()
        self.tap_ids = sorted(tap_dims)
        self.proj = nn.ModuleDict({str(i): nn.Sequential(nn.Conv1d(d, c, 1), nn.BatchNorm1d(c), nn.ReLU())
                                   for i, d in tap_dims.items()})
        layers, cin = [], c * len(tap_dims)
        for d in dilations:
            layers += [nn.Conv1d(cin, c, k, padding=d * (k // 2), dilation=d), nn.BatchNorm1d(c), nn.ReLU()]
            cin = c
        self.net = nn.Sequential(*layers, nn.Dropout(0.3), nn.Conv1d(c, 1, 1))

    def forward(self, maps: Dict[int, torch.Tensor]) -> torch.Tensor:
        T = max(maps[i].shape[-1] for i in self.tap_ids)
        feats = []
        for i in self.tap_ids:
            m = self.proj[str(i)](maps[i].flatten(1, 2))
            feats.append(F.interpolate(m, size=T, mode="linear", align_corners=False) if m.shape[-1] != T else m)
        return self.net(torch.cat(feats, 1)).squeeze(1)      # (B, T) logits
