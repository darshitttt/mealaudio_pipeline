"""E-PANNs (pruned PANNs Cnn14) support.

Two ways to get the model:
  * --impl repo    : import YOUR copy of the E-PANNs code:  --repo_dir /path/to/E-PANNs --model_import "<module>:Cnn14_pruned"
  * --impl builtin : the self-contained reference below, written from the module tree you printed (same module / parameter
                     names as the PANNs / torchlibrosa checkpoints, so the checkpoint loads with strict name matching).
Whatever you use, load_model() prints the missing / unexpected checkpoint keys - check that list is empty.
Input: mono waveform (B, N) float in [-1, 1] at 32 kHz.  Output: dict(clipwise_output (B,527) sigmoid, embedding (B,2048)).
The log-mel front end (conv-based STFT + mel matrix) is INSIDE the model, hence inside the exported ONNX graph.
"""
import importlib
import json
import math
import sys
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_KW = dict(sample_rate=32000, window_size=1024, hop_size=320, mel_bins=64, fmin=50, fmax=14000, classes_num=527)


# ----------------------------------------------------------------------------- front end (torchlibrosa-compatible)
def mel_filterbank(sr: int, n_fft: int, n_mels: int, fmin: float, fmax: float) -> np.ndarray:
    """Slaney-style mel filterbank (same recipe as librosa.filters.mel), shape (n_fft//2+1, n_mels)."""
    f_sp, min_log_hz = 200.0 / 3, 1000.0
    min_log_mel, logstep = min_log_hz / f_sp, math.log(6.4) / 27.0
    to_mel = lambda f: np.where(f >= min_log_hz, min_log_mel + np.log(np.maximum(f, 1e-9) / min_log_hz) / logstep, f / f_sp)
    to_hz = lambda m: np.where(m >= min_log_mel, min_log_hz * np.exp(logstep * (m - min_log_mel)), f_sp * m)
    fftfreqs = np.linspace(0, sr / 2, n_fft // 2 + 1)
    mel_f = to_hz(np.linspace(to_mel(np.array(fmin)), to_mel(np.array(fmax)), n_mels + 2))
    fdiff = np.diff(mel_f)
    ramps = mel_f[:, None] - fftfreqs[None, :]
    w = np.maximum(0, np.minimum(-ramps[:-2] / fdiff[:-1, None], ramps[2:] / fdiff[1:, None]))
    w *= (2.0 / (mel_f[2:] - mel_f[:-2]))[:, None]
    return w.T.astype(np.float32)


class STFT(nn.Module):
    def __init__(self, n_fft=1024, hop=320):
        super().__init__()
        self.n_fft = n_fft
        self.conv_real = nn.Conv1d(1, n_fft // 2 + 1, n_fft, stride=hop, padding=0, bias=False)
        self.conv_imag = nn.Conv1d(1, n_fft // 2 + 1, n_fft, stride=hop, padding=0, bias=False)
        # DFT * periodic Hann: replaced by the checkpoint values when one is loaded
        win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n_fft) / n_fft)
        dft = np.fft.fft(np.eye(n_fft))[:, : n_fft // 2 + 1] * win[:, None]
        self.conv_real.weight.data = torch.tensor(np.real(dft).T[:, None, :], dtype=torch.float32)
        self.conv_imag.weight.data = torch.tensor(np.imag(dft).T[:, None, :], dtype=torch.float32)

    def forward(self, x):                                         # (B, N)
        x = F.pad(x[:, None, :], (self.n_fft // 2, self.n_fft // 2), mode="reflect")
        return self.conv_real(x).transpose(1, 2)[:, None], self.conv_imag(x).transpose(1, 2)[:, None]   # (B,1,T,513)


class Spectrogram(nn.Module):
    def __init__(self, n_fft, hop):
        super().__init__()
        self.stft = STFT(n_fft, hop)

    def forward(self, x):
        r, i = self.stft(x)
        return r ** 2 + i ** 2


class LogmelFilterBank(nn.Module):
    def __init__(self, sr, n_fft, n_mels, fmin, fmax, amin=1e-10):
        super().__init__()
        self.amin = amin
        self.melW = nn.Parameter(torch.tensor(mel_filterbank(sr, n_fft, n_mels, fmin, fmax)), requires_grad=False)

    def forward(self, x):                                         # (B,1,T,513) power -> (B,1,T,mel)
        return 10.0 * torch.log10(torch.clamp(torch.matmul(x, self.melW), min=self.amin))


class ConvBlockPruned(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, 1, 1, bias=False)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn1, self.bn2 = nn.BatchNorm2d(cout), nn.BatchNorm2d(cout)

    def forward(self, x, pool):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        return F.avg_pool2d(x, pool) if pool != (1, 1) else x


class Cnn14Pruned(nn.Module):
    """Module / parameter names follow the model you printed (and the PANNs checkpoints)."""

    def __init__(self, sample_rate=32000, window_size=1024, hop_size=320, mel_bins=64, fmin=50, fmax=14000, classes_num=527,
                 channels=(64, 128, 256, 256, 512, 1024), fc_dim=2048):
        super().__init__()
        self.spectrogram_extractor = Spectrogram(window_size, hop_size)
        self.logmel_extractor = LogmelFilterBank(sample_rate, window_size, mel_bins, fmin, fmax)
        self.bn0 = nn.BatchNorm2d(mel_bins)
        cin, blocks = 1, []
        for c in channels:
            blocks.append(ConvBlockPruned(cin, c)); cin = c
        self.conv_block1, self.conv_block2, self.conv_block3, self.conv_block4, self.conv_block5, self.conv_block6 = blocks
        self.fc1 = nn.Linear(channels[-1], fc_dim)
        self.fc_audioset = nn.Linear(fc_dim, classes_num)

    def forward(self, wave: torch.Tensor) -> Dict[str, torch.Tensor]:
        x = self.logmel_extractor(self.spectrogram_extractor(wave))       # (B,1,T,mel)
        x = self.bn0(x.transpose(1, 3)).transpose(1, 3)
        for i, blk in enumerate((self.conv_block1, self.conv_block2, self.conv_block3, self.conv_block4, self.conv_block5, self.conv_block6)):
            x = F.dropout(blk(x, (2, 2) if i < 5 else (1, 1)), p=0.2, training=self.training)
        x = x.mean(dim=3)
        x = x.max(dim=2).values + x.mean(dim=2)
        x = F.dropout(x, p=0.5, training=self.training)
        emb = F.dropout(F.relu(self.fc1(x)), p=0.5, training=self.training)
        return {"clipwise_output": torch.sigmoid(self.fc_audioset(emb)), "embedding": emb}


# ----------------------------------------------------------------------------- loading
def load_model(impl: str = "builtin", ckpt: Optional[str] = None, repo_dir: Optional[str] = None,
               model_import: Optional[str] = None, ctor_json: Optional[str] = None, ckpt_key: str = "model") -> nn.Module:
    kw = {**DEFAULT_KW, **(json.loads(ctor_json) if ctor_json else {})}
    if impl == "repo":
        assert repo_dir and model_import, "--impl repo needs --repo_dir and --model_import 'module:ClassName'"
        sys.path.insert(0, repo_dir)
        mod, cls = model_import.split(":")
        model = getattr(importlib.import_module(mod), cls)(**kw)
    else:
        model = Cnn14Pruned(**{k: v for k, v in kw.items() if k in Cnn14Pruned.__init__.__code__.co_varnames})
    if ckpt:
        sd = torch.load(ckpt, map_location="cpu")
        if isinstance(sd, dict) and ckpt_key in sd and isinstance(sd[ckpt_key], dict):
            sd = sd[ckpt_key]
        res = model.load_state_dict(sd, strict=False)
        print(f"[load_model] missing keys: {list(res.missing_keys)}\n[load_model] unexpected keys: {list(res.unexpected_keys)}")
    return model.eval()


def clipwise(model: nn.Module, wave: torch.Tensor) -> torch.Tensor:
    out = model(wave)
    return out["clipwise_output"] if isinstance(out, dict) else out[0]


def add_model_args(ap):
    ap.add_argument("--impl", choices=["builtin", "repo"], default="builtin")
    ap.add_argument("--ckpt", default=None, help="E-PANNs checkpoint (.pth)")
    ap.add_argument("--ckpt_key", default="model", help="key of the state dict inside the checkpoint, if any")
    ap.add_argument("--repo_dir", default=None)
    ap.add_argument("--model_import", default=None, help="e.g. 'models:Cnn14_pruned' (module path inside --repo_dir : class)")
    ap.add_argument("--ctor_json", default=None, help="constructor kwargs as JSON, overriding the PANNs defaults")
