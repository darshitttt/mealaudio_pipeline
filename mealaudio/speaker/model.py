"""Speaker-embedding branch: consumes the frozen tag backbone's intermediate feature maps AND its log-mel.

    mel (B,128,T100) --IN--> conv stem (100 -> 25 fps) ----------------\
    tap stride-4 map (B,24,32,T25) --flatten/1x1--> (B,c_t,T25) --------+--> concat -> 1x1 -> 3x SE-residual
    tap stride-8 map (B,40,16,T12) --flatten/1x1--> upsample to T25 ----/    TDNN blocks -> MFA -> attentive
                                                                              stats pooling -> 192-d embedding
Only Conv1d / BatchNorm / ReLU / Sigmoid / Softmax / mean / std: mobile friendly (~2.5M params at c=256).
"""
import math
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F


class SE(nn.Module):
    def __init__(self, c, r=8):
        super().__init__()
        self.f1, self.f2 = nn.Conv1d(c, c // r, 1), nn.Conv1d(c // r, c, 1)

    def forward(self, x):
        s = x.mean(-1, keepdim=True)
        return x * torch.sigmoid(self.f2(F.relu(self.f1(s))))


class SERes(nn.Module):
    def __init__(self, c, dil):
        super().__init__()
        self.c1 = nn.Sequential(nn.Conv1d(c, c, 1), nn.BatchNorm1d(c), nn.ReLU())
        self.c2 = nn.Sequential(nn.Conv1d(c, c, 3, padding=dil, dilation=dil), nn.BatchNorm1d(c), nn.ReLU())
        self.c3 = nn.Sequential(nn.Conv1d(c, c, 1), nn.BatchNorm1d(c))
        self.se = SE(c)

    def forward(self, x):
        return F.relu(x + self.se(self.c3(self.c2(self.c1(x)))))


class AttentiveStatsPool(nn.Module):
    def __init__(self, c, att=128):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(c, att, 1), nn.Tanh(), nn.Conv1d(att, c, 1))

    def forward(self, x):
        w = torch.softmax(self.net(x), dim=-1)
        mu = (w * x).sum(-1)
        sd = torch.sqrt(((w * x * x).sum(-1) - mu ** 2).clamp(min=1e-5))
        return torch.cat([mu, sd], 1)


class SpeakerBranch(nn.Module):
    def __init__(self, tap_dims: Dict[int, int], n_mels: int = 128, c: int = 256, tap_c: int = 96, emb: int = 192):
        """tap_dims: {features_layer_index: C*F' (flattened channel dim of that feature map)}."""
        super().__init__()
        self.tap_ids = sorted(tap_dims)
        self.mel_norm = nn.InstanceNorm1d(n_mels)                      # per-utterance mean/var norm (CMVN)
        self.stem = nn.Sequential(
            nn.Conv1d(n_mels, c, 5, padding=2), nn.BatchNorm1d(c), nn.ReLU(),
            nn.Conv1d(c, c, 3, stride=2, padding=1), nn.BatchNorm1d(c), nn.ReLU(),
            nn.Conv1d(c, c, 3, stride=2, padding=1), nn.BatchNorm1d(c), nn.ReLU())
        self.tap_proj = nn.ModuleDict({str(i): nn.Sequential(nn.Conv1d(d, tap_c, 1), nn.BatchNorm1d(tap_c), nn.ReLU())
                                       for i, d in tap_dims.items()})
        self.fuse = nn.Sequential(nn.Conv1d(c + tap_c * len(tap_dims), c, 1), nn.BatchNorm1d(c), nn.ReLU())
        self.blocks = nn.ModuleList([SERes(c, d) for d in (2, 3, 4)])
        self.mfa = nn.Sequential(nn.Conv1d(3 * c, 3 * c, 1), nn.ReLU())
        self.pool = AttentiveStatsPool(3 * c)
        self.bn = nn.BatchNorm1d(6 * c)
        self.fc = nn.Linear(6 * c, emb)
        self.out_bn = nn.BatchNorm1d(emb)
        self.emb_dim = emb

    def forward(self, mel: torch.Tensor, maps: Dict[int, torch.Tensor]) -> torch.Tensor:
        x = self.stem(self.mel_norm(mel))                              # (B,c,T25)
        T = x.shape[-1]
        feats = [x]
        for i in self.tap_ids:
            m = maps[i]
            m = m.flatten(1, 2)                                        # (B,C*F',T')
            m = self.tap_proj[str(i)](m)
            feats.append(F.interpolate(m, size=T, mode="linear", align_corners=False) if m.shape[-1] != T else m)
        x = self.fuse(torch.cat(feats, 1))
        outs = []
        for b in self.blocks:
            x = b(x)
            outs.append(x)
        x = self.mfa(torch.cat(outs, 1))
        return self.out_bn(self.fc(self.bn(self.pool(x))))


class AAMSoftmax(nn.Module):
    """ArcFace / additive angular margin softmax with linear margin warm-up."""

    def __init__(self, emb: int, n_classes: int, margin: float = 0.2, scale: float = 30.0):
        super().__init__()
        self.W = nn.Parameter(torch.randn(n_classes, emb) * 0.01)
        self.m_target, self.s, self.m = margin, scale, 0.0

    def forward(self, e: torch.Tensor, y: torch.Tensor):
        cos = F.linear(F.normalize(e), F.normalize(self.W)).clamp(-1 + 1e-7, 1 - 1e-7)
        th = torch.acos(cos)
        target = torch.cos(th + self.m)
        onehot = F.one_hot(y, cos.shape[1]).bool()
        logits = self.s * torch.where(onehot, target, cos)
        return F.cross_entropy(logits, y), (cos.argmax(1) == y).float().mean()


def build_taps(backbone, tap_strides: List[int]):
    """Map requested time-strides to (features index, flattened dim) using the backbone's own geometry."""
    ids = {s: backbone.stride_taps[s] for s in tap_strides}
    device = next(backbone.parameters()).device
    dims, dummy = {}, torch.zeros(1, 32000, device=device)
    out = backbone(dummy, taps=list(ids.values()))
    for s, i in ids.items():
        m = out["maps"][i]
        dims[i] = m.shape[1] * m.shape[2]
    return dims
