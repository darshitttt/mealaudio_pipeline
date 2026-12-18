import argparse
import json
from typing import Dict, List, Optional

import numpy as np
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve
from torch.utils.data import DataLoader

from ..common.backbone import Backbone
from ..common.io import read_jsonl
from .data import TagDataset
from .model import TagModel


@torch.no_grad()
def predict(model: TagModel, wave: torch.Tensor, window_s: Optional[float] = None, hop_s: Optional[float] = None,
            sr: int = 32000) -> torch.Tensor:
    """Clip probabilities (B,K). window_s=None: one pass over the whole clip. Else: sliding windows (the deployment
    regime) and max-aggregation over windows, so numbers are comparable with full-clip labels."""
    if window_s is None:
        return torch.sigmoid(model(wave)[0].float())
    w, h = int(window_s * sr), int((hop_s or window_s / 2) * sr)
    if wave.shape[-1] <= w:
        return torch.sigmoid(model(wave)[0].float())
    chunks = wave.unfold(-1, w, h)                                  # (B, nW, w)
    B, nW, _ = chunks.shape
    p = torch.sigmoid(model(chunks.reshape(B * nW, w))[0].float()).view(B, nW, -1)
    active = chunks.pow(2).mean(-1).sqrt() > 1e-3        # (B, nW): drop near-silent / zero-padded windows
    p = p.masked_fill(~active[..., None], 0.0)
    
    return p.topk(min(2, nW), dim=1).values.mean(1)      # mean of the top-2 windows instead of max
    #return p.max(1).values


def collect(model, loader, device, **kw):
    model.eval()
    P, Y = [], []
    for wav, y, *_ in loader:
        P.append(predict(model, wav.to(device), **kw).cpu())
        Y.append(y)
    return torch.cat(P).numpy(), torch.cat(Y).numpy()


def metrics(P: np.ndarray, Y: np.ndarray, names: List[str], thresholds: Optional[np.ndarray] = None) -> Dict:
    ap, f1, thr = {}, {}, np.zeros(P.shape[1]) + 0.5
    for k, n in enumerate(names):
        if Y[:, k].sum() == 0 or Y[:, k].sum() == len(Y):
            continue
        ap[n] = float(average_precision_score(Y[:, k], P[:, k]))
        pr, rc, th = precision_recall_curve(Y[:, k], P[:, k])
        f = 2 * pr * rc / np.maximum(pr + rc, 1e-9)
        j = int(np.argmax(f[:-1])) if len(th) else 0
        thr[k] = th[j] if len(th) else 0.5
        if thresholds is not None:
            pred = P[:, k] >= thresholds[k]
            tp = (pred & (Y[:, k] > 0)).sum()
            f1[n] = float(2 * tp / max(pred.sum() + (Y[:, k] > 0).sum(), 1))
        else:
            f1[n] = float(f[:-1][j]) if len(th) else 0.0
    return {"mAP": float(np.mean(list(ap.values()))) if ap else 0.0, "AP": ap, "F1": f1,
            "macro_F1": float(np.mean(list(f1.values()))) if f1 else 0.0, "thresholds_best_f1": thr.tolist()}


def load_tag_model(ckpt_path: str, device: str = "cpu", cache_dir: str = None) -> TagModel:
    ck = torch.load(ckpt_path, map_location="cpu")
    bb = Backbone(ck["backbone"], sr=ck["sr"], n_mels=ck["n_mels"])
    m = TagModel(bb, len(ck["classes"]), hidden=ck["hidden"], init_from_pretrained=False)
    #m.head.load_state_dict(ck["head"])
    sd = ck["head"]
    if "mix" not in sd:   # checkpoints from before this change = pure mean pooling
        sd = {**sd, "mix": torch.full((len(ck["classes"]),), -20.0)}
    m.head.load_state_dict(sd)
    m.thresholds = np.array(ck.get("thresholds", [0.5] * len(ck["classes"])))
    m.class_names = [c["name"] for c in ck["classes"]]
    return m.to(device).eval()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--clip_s", type=float, default=10.0)
    ap.add_argument("--window_s", type=float, default=None)
    ap.add_argument("--hop_s", type=float, default=None)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = load_tag_model(a.ckpt, dev)
    ds = TagDataset(read_jsonl(a.manifest), len(m.class_names), sr=m.backbone.sr, clip_s=a.clip_s, train=False)
    P, Y = collect(m, DataLoader(ds, a.batch_size, num_workers=a.workers), dev, window_s=a.window_s, hop_s=a.hop_s,
                   sr=m.backbone.sr)
    r = metrics(P, Y, m.class_names, m.thresholds)
    print(json.dumps({k: v for k, v in r.items() if k != "thresholds_best_f1"}, indent=1))


if __name__ == "__main__":
    main()
