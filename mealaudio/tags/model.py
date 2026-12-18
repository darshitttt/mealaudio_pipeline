"""Tag head on top of the frozen EfficientAT feature map.

    fmap (B,C,F',T') --mean over F'--> (B,C,T') --1x1 conv--> hidden --Hardswish--> 1x1 conv --> logits

* `clip_logits`  : pooling of the hidden pre-activation over time (identical to the pretrained AudioSet head's
                   avg-pool -> Linear order, so the pretrained weights are an exact warm start)
* `frame_logits` : the same two layers applied per time step (coarse event timing, 1 step ~ 0.32 s)
Everything is 1x1 convs / mean / Hardswish: trivially exportable to ONNX / TFLite / ExecuTorch.
"""
from typing import List, Optional

import torch
import torch.nn as nn
import math


class TagHead(nn.Module):
    def __init__(self, in_ch: int, n_classes: int, hidden: int = 1280, dropout: float = 0.2,
                 max_mix_init: float = 3e-4):
        super().__init__()
        self.fc1 = nn.Conv1d(in_ch, hidden, 1)
        self.act = nn.Hardswish()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Conv1d(hidden, n_classes, 1)
        self.mix = nn.Parameter(torch.full((n_classes,), math.log(max_mix_init / (1 - max_mix_init))))

    def forward(self, fmap: torch.Tensor):
        x = fmap.mean(dim=2)                              # (B,C,T')
        h = self.fc1(x)                                   # (B,H,T')
        #clip = self.fc2(self.drop(self.act(h.mean(-1, keepdim=True)))).squeeze(-1)   # (B,K)
        #frame = self.fc2(self.drop(self.act(h)))          # (B,K,T')
        mean_logit = self.fc2(self.drop(self.act(h.mean(-1, keepdim=True)))).squeeze(-1)
        frame = self.fc2(self.drop(self.act(h)))
        a = torch.sigmoid(self.mix)
        clip = (1 - a) * mean_logit + a * frame.max(-1).values
        return clip, frame

    @torch.no_grad()
    def init_from_pretrained(self, classifier: nn.Sequential, rows_527: List[int]):
        """classifier: EfficientAT head [pool, flatten, Linear(C,H), act, drop, Linear(H,527)]; rows_527: taxonomy -> AudioSet idx."""
        lin1, lin2 = classifier[2], classifier[5]
        if lin1.weight.shape[0] != self.fc1.out_channels or lin1.weight.shape[1] != self.fc1.in_channels:
            print("[TagHead] hidden size differs from pretrained -> random init")
            return
        self.fc1.weight.copy_(lin1.weight.unsqueeze(-1))
        self.fc1.bias.copy_(lin1.bias)
        self.fc2.weight.copy_(lin2.weight[rows_527].unsqueeze(-1))
        self.fc2.bias.copy_(lin2.bias[rows_527])


class TagModel(nn.Module):
    """Frozen backbone + trainable head. Only `head` parameters have requires_grad."""

    def __init__(self, backbone, n_classes: int, hidden: int = 1280, dropout: float = 0.2,
                 rows_527: Optional[List[int]] = None, init_from_pretrained: bool = True):
        super().__init__()
        self.backbone = backbone
        self.head = TagHead(backbone.out_channels, n_classes, hidden, dropout)
        if init_from_pretrained and rows_527 is not None:
            self.head.init_from_pretrained(backbone.pretrained_classifier, rows_527)

    def forward(self, wave: torch.Tensor):
        out = self.backbone(wave)           # runs under no_grad
        return self.head(out["final"])

    def head_state(self):
        return self.head.state_dict()
