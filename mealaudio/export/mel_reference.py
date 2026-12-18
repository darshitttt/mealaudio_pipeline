"""Pure-NumPy re-implementation of the EfficientAT front end = the spec for the Kotlin / C++ port.

Pipeline (32 kHz mono float in [-1,1]):
  1. pre-emphasis        y[n] = x[n+1] - 0.97 * x[n]                  (length N-1)
  2. STFT                n_fft=1024, hop=320, centre=True (reflect-pad 512 both sides), window = non-periodic Hann(800)
                         zero-padded symmetrically to 1024 (112 left / 112 right), power spectrum |X|^2, 513 bins
  3. mel filterbank      128 Kaldi-style triangular filters, 0-15000 Hz, matrix (128,513) stored in mel_constants.npz
  4. log                 log(mel + 1e-5)
  5. normalise           (log + 4.5) / 5
Frames = 1 + (N-1)//320.   Use the stored matrix (do not recompute it on the phone).

  python -m mealaudio.export.mel_reference --out_dir exports/tags_mn10 [--backbone mn10_as]   # writes mel_constants.npz, checks parity

mel_reference() is numpy-only; torch is imported only by make_constants() / parity() (export time).
"""
import argparse
import os

import numpy as np

N_FFT, HOP, WIN = 1024, 320, 800


def make_constants(bb) -> dict:
    """Pull the exact filterbank / window the pretrained model uses out of the torch front end."""
    import torch
    import torchaudio
    m = bb.mel
    basis, _ = torchaudio.compliance.kaldi.get_mel_banks(m.n_mels, m.n_fft, m.sr, m.fmin, m.fmax,
                                                         vtln_low=100.0, vtln_high=-500., vtln_warp_factor=1.0)
    basis = torch.nn.functional.pad(basis, (0, 1)).numpy().astype(np.float32)        # (128, 513)
    win = np.zeros(N_FFT, np.float32)
    lo = (N_FFT - WIN) // 2
    win[lo: lo + WIN] = torch.hann_window(WIN, periodic=False).numpy()
    return {"mel_basis": basis, "window": win, "sr": np.array(m.sr), "hop": np.array(HOP),
            "preemph": np.array(0.97, np.float32)}


def mel_reference(wave: np.ndarray, c: dict) -> np.ndarray:
    x = (wave[1:] - c["preemph"] * wave[:-1]).astype(np.float32)
    xp = np.pad(x, (N_FFT // 2, N_FFT // 2), mode="reflect")
    n_fr = 1 + len(x) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n_fr)[:, None]
    spec = np.fft.rfft(xp[idx] * c["window"][None, :], axis=1)
    power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)                   # (T, 513)
    mel = c["mel_basis"] @ power.T                                                  # (128, T)
    return ((np.log(mel + 1e-5) + 4.5) / 5.0).astype(np.float32)


def parity(bb, c, secs=3.0, seed=0) -> float:
    import torch
    rng = np.random.default_rng(seed)
    w = (0.1 * rng.standard_normal(int(secs * bb.sr))).astype(np.float32)
    with torch.no_grad():
        ref = bb.mel(torch.from_numpy(w)[None])[0].numpy()
    return float(np.abs(ref - mel_reference(w, c)).max())


def main(argv=None):
    from ..common.backbone import Backbone
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--backbone", default="mn10_as")
    a = ap.parse_args(argv)
    bb = Backbone(a.backbone)
    c = make_constants(bb)
    os.makedirs(a.out_dir, exist_ok=True)
    np.savez(os.path.join(a.out_dir, "mel_constants.npz"), **c)
    print("max |torch - numpy| on the normalised log-mel:", parity(bb, c))


if __name__ == "__main__":
    main()
