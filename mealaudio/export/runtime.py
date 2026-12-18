"""Run an EXPORTED tag graph exactly as the phone does (torch-free: numpy + onnxruntime).

Two graph modes, both described by <export_dir>/deploy_config.json:
  tags_only  (EfficientAT mn*)  input 'mel'  (1,1,128,T): NumPy log-mel front end (mel_reference.py) runs outside the graph
  tags_wave  (E-PANNs)          input 'wave' (B, N):       the front end is inside the graph; may have a dynamic batch axis
Output of both: tag_probs (B, K) in the class order of deploy_config['tag_classes'].
"""
import json
import os
from typing import Optional

import numpy as np

from ..common.audio_np import sliding_windows

TAG_MODES = ("tags_only", "tags_wave")


def load_deploy_config(export_dir: str) -> dict:
    with open(os.path.join(export_dir, "deploy_config.json")) as f:
        return json.load(f)


def graph_path(export_dir: str, precision: str) -> str:
    return os.path.join(export_dir, f"tags_{precision}.onnx")


class TagGraph:
    def __init__(self, export_dir: str, precision: str = "fp32", threads: int = 1, batch: int = 8):
        import onnxruntime as ort
        self.cfg = load_deploy_config(export_dir)
        self.mode = self.cfg.get("mode")
        assert self.mode in TAG_MODES, f"{export_dir}: not a tags-only export (mode={self.mode}); use export_onnx --tags_only"
        self.path = graph_path(export_dir, precision)
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(self.path, so, providers=["CPUExecutionProvider"])
        self.input_name = self.cfg.get("input", {}).get("name", "mel" if self.mode == "tags_only" else "wave")
        self.sr, self.win_s, self.hop_s = self.cfg["sample_rate"], self.cfg["window_s"], self.cfg["hop_s"]
        self.classes = self.cfg["tag_classes"]
        self.thresholds = np.array(self.cfg["tag_thresholds_calibrated_on_2s_windows"], np.float32)
        self.batched = self.mode == "tags_wave" and bool(self.cfg.get("dynamic_batch"))
        self.batch = batch
        self.consts = dict(np.load(os.path.join(export_dir, "mel_constants.npz"))) if self.mode == "tags_only" else None

    def window_probs(self, W: np.ndarray) -> np.ndarray:
        """W: (n, win) waveform windows at self.sr -> (n, K) probabilities."""
        if len(W) == 0:
            return np.zeros((0, len(self.classes)), np.float32)
        if self.mode == "tags_only":
            from .mel_reference import mel_reference
            return np.stack([self.sess.run(None, {"mel": mel_reference(w, self.consts)[None, None]})[0][0] for w in W])
        if self.batched:
            return np.concatenate([self.sess.run(None, {self.input_name: W[i:i + self.batch]})[0] for i in range(0, len(W), self.batch)])
        return np.concatenate([self.sess.run(None, {self.input_name: w[None]})[0] for w in W])

    def series(self, x: np.ndarray, win_s: Optional[float] = None, hop_s: Optional[float] = None, pad_short: bool = False) -> np.ndarray:
        """Whole recording -> (frames, K); frame f = window starting at f * hop_s (deployment hop by default)."""
        W = sliding_windows(x, int((win_s or self.win_s) * self.sr), int((hop_s or self.hop_s) * self.sr), pad_short)
        return self.window_probs(W.astype(np.float32)).astype(np.float32)
