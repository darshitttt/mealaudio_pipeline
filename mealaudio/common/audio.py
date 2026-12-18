"""Audio I/O and waveform-domain augmentation (all torch, CPU, runs inside DataLoader workers)."""
import math
import random
from typing import List, Optional

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as AF


# --------------------------------------------------------------------------- I/O
def audio_info(path: str):
    """(num_frames, samplerate)"""
    try:
        i = sf.info(path)
        return i.frames, i.samplerate
    except Exception:
        import librosa
        sr = librosa.get_samplerate(path)
        dur = librosa.get_duration(path=path)
        return int(dur * sr), sr


def load_audio(path: str, sr: int, start_s: float = 0.0, dur_s: Optional[float] = None) -> torch.Tensor:
    """Load a (segment of a) file as mono float32 at `sr`. Start/dur are in seconds of the *file*."""
    try:
        with sf.SoundFile(path) as f:
            fsr = f.samplerate
            start = int(round(start_s * fsr))
            frames = -1 if dur_s is None else int(round(dur_s * fsr))
            if start > 0:
                f.seek(min(start, f.frames))
            x = f.read(frames=frames, dtype="float32", always_2d=True)
        x = torch.from_numpy(x.mean(axis=1))
    except Exception:
        import librosa  # fallback for mp3/m4a etc.
        y, fsr = librosa.load(path, sr=None, mono=True, offset=start_s, duration=dur_s)
        x = torch.from_numpy(y.astype(np.float32))
    if fsr != sr and x.numel() > 0:
        x = AF.resample(x, fsr, sr)
    return x


def fix_length(x: torch.Tensor, n: int, random_crop: bool = True, pad_mode: str = "zeros") -> torch.Tensor:
    """Crop or pad (zeros or tiling) a 1-D waveform to exactly n samples."""
    L = x.numel()
    if L == n:
        return x
    if L > n:
        s = random.randint(0, L - n) if random_crop else 0
        return x[s:s + n]
    if L == 0:
        return torch.zeros(n)
    if pad_mode == "tile":
        reps = math.ceil(n / L)
        return x.repeat(reps)[:n]
    out = torch.zeros(n)
    s = random.randint(0, n - L) if random_crop else 0
    out[s:s + L] = x
    return out


def rms(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return torch.sqrt(torch.mean(x ** 2) + eps)


def peak_normalize(x: torch.Tensor, peak: float = 0.99) -> torch.Tensor:
    m = x.abs().max()
    return x if m < 1e-6 else x * (peak / m)


# --------------------------------------------------------------------------- augmentation
def mix_at_snr(clean: torch.Tensor, noise: torch.Tensor, snr_db: float) -> torch.Tensor:
    noise = fix_length(noise, clean.numel(), pad_mode="tile")
    c, n = rms(clean), rms(noise)
    scale = c / (n * (10 ** (snr_db / 20)))
    return clean + noise * scale


def synthetic_rir(sr: int, rt60: float) -> torch.Tensor:
    """Exponentially decaying noise: cheap stand-in for a measured RIR (RT60 in seconds)."""
    n = int(sr * min(max(rt60, 0.1) * 1.2, 1.5))
    t = torch.arange(n) / sr
    decay = torch.exp(-6.9078 * t / rt60)  # -60 dB at t = rt60
    rir = torch.randn(n) * decay
    rir[0] = 1.0  # direct path
    rir = rir / rir.abs().max()
    return rir


def apply_rir(x: torch.Tensor, rir: torch.Tensor) -> torch.Tensor:
    y = AF.fftconvolve(x, rir)[: x.numel()]
    return y * (rms(x) / rms(y))


def random_lowpass(x: torch.Tensor, sr: int, lo: float = 4000., hi: float = 15000.) -> torch.Tensor:
    cutoff = random.uniform(lo, min(hi, sr / 2 - 100))
    return AF.lowpass_biquad(x, sr, cutoff)


def random_eq(x: torch.Tensor, sr: int) -> torch.Tensor:
    """Random mic/device colouration: one random peaking filter."""
    f = random.uniform(150, 6000)
    return AF.equalizer_biquad(x, sr, f, random.uniform(-8, 8), random.uniform(0.5, 2.0))


def bandlimit_resample(x: torch.Tensor, sr: int, via: int = 16000) -> torch.Tensor:
    """Simulate audio that was captured at `via` Hz and upsampled to `sr` (e.g. VoxCeleb/NOTSOFAR/DiPCo)."""
    if via >= sr:
        return x
    return AF.resample(AF.resample(x, sr, via), via, sr)[: x.numel()]


class NoiseBank:
    """Random access to background-noise files listed one-path-per-line in a text file."""

    def __init__(self, list_file: Optional[str], sr: int):
        self.sr = sr
        self.files: List[str] = []
        if list_file:
            with open(list_file) as f:
                self.files = [l.strip() for l in f if l.strip()]

    def __len__(self):
        return len(self.files)

    def sample(self, dur_s: float) -> Optional[torch.Tensor]:
        if not self.files:
            return None
        for _ in range(3):
            p = random.choice(self.files)
            try:
                n, fsr = audio_info(p)
                total = n / fsr
                s = random.uniform(0, max(0.0, total - dur_s))
                x = load_audio(p, self.sr, s, dur_s)
                if x.numel() > 0:
                    return x
            except Exception:
                continue
        return None


class Augmenter:
    """Waveform-domain robustness augmentation.

    cfg keys (all optional): noise_prob, snr_db [lo, hi], rir_prob, rt60 [lo, hi], gain_db [lo, hi],
    eq_prob, lowpass_prob, bandlimit_16k_prob
    """

    def __init__(self, cfg: dict, sr: int, noise_bank: Optional[NoiseBank] = None):
        self.c = cfg or {}
        self.sr = sr
        self.noise = noise_bank

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        c, sr = self.c, self.sr
        if random.random() < c.get("rir_prob", 0.0):
            lo, hi = c.get("rt60", [0.2, 1.0])
            x = apply_rir(x, synthetic_rir(sr, random.uniform(lo, hi)))
        if random.random() < c.get("eq_prob", 0.0):
            x = random_eq(x, sr)
        if random.random() < c.get("lowpass_prob", 0.0):
            x = random_lowpass(x, sr)
        if random.random() < c.get("bandlimit_16k_prob", 0.0):
            x = bandlimit_resample(x, sr, 16000)
        if self.noise is not None and len(self.noise) and random.random() < c.get("noise_prob", 0.0):
            n = self.noise.sample(x.numel() / sr)
            if n is not None:
                lo, hi = c.get("snr_db", [0, 20])
                x = mix_at_snr(x, n, random.uniform(lo, hi))
        lo, hi = c.get("gain_db", [-6, 6])
        x = x * (10 ** (random.uniform(lo, hi) / 20))
        return x.clamp(-1.0, 1.0)
