"""Torch-free audio helpers (numpy, scipy, soundfile): used by everything that runs the EXPORTED graphs
(series extraction, ONNX evaluation, E-PANNs calibration), i.e. the code path that mirrors the phone."""
import math
from typing import Optional

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def audio_duration(path: str) -> float:
    try:
        i = sf.info(path)
        return i.frames / i.samplerate
    except Exception:
        import librosa
        return float(librosa.get_duration(path=path))


def load_segment(path: str, sr: int, start_s: float = 0.0, dur_s: Optional[float] = None) -> np.ndarray:
    """Mono float32 at `sr`; reads only the requested part of the file (start/dur in seconds of the file)."""
    try:
        with sf.SoundFile(path) as f:
            fsr = f.samplerate
            if start_s > 0:
                f.seek(min(int(round(start_s * fsr)), f.frames))
            x = f.read(frames=-1 if dur_s is None else int(round(dur_s * fsr)), dtype="float32", always_2d=True).mean(1)
    except Exception:
        import librosa  # mp3 / m4a fallback
        x, fsr = librosa.load(path, sr=None, mono=True, offset=start_s, duration=dur_s)
    if fsr != sr and len(x):
        g = math.gcd(int(fsr), sr)
        x = resample_poly(x, sr // g, int(fsr) // g)
    return np.asarray(x, np.float32)


def n_windows(n_samples: int, win: int, hop: int) -> int:
    return 0 if n_samples < win else 1 + (n_samples - win) // hop


def sliding_windows(x: np.ndarray, win: int, hop: int, pad_short: bool = True) -> np.ndarray:
    """(n_windows, win). A clip shorter than one window is zero-padded to one window (pad_short) or gives 0 windows."""
    if len(x) < win:
        if not pad_short:
            return np.zeros((0, win), np.float32)
        x = np.pad(x, (0, win - len(x)))
    n = n_windows(len(x), win, hop)
    return np.stack([x[i * hop: i * hop + win] for i in range(n)])
