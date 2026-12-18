"""OPTIONAL: fine-tune a tag head on the frozen E-PANNs embedding (2048-d) with your manifests.

  python -m mealaudio.epanns.train_head --ckpt E-PANNs.pth --impl repo --repo_dir ... --model_import "models:Cnn14_pruned" \
      --classes configs/classes/meal22.txt --manifest_dir data/tags_v2 --out_dir runs/epanns_head --epochs 10

The head is one linear layer initialised from the matching rows of the pretrained AudioSet layer (so epoch 0 equals the zero-shot
model), trained with BCE on the clip labels with the same augmentation / mixup / balanced sampling as mealaudio.tags.train.
The backbone stays frozen. Output: head.pt, loaded by export_onnx --head_ckpt. Needs torchaudio (the shared augmentation code).
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader

from ..common.config import seed_everything, worker_init_fn
from ..common.io import read_jsonl
from ..tags.data import TagDataset, class_balanced_sampler
from ..tags.ontology import AudioSetOntology, Taxonomy
from .model import add_model_args, load_model


@torch.no_grad()
def evaluate(model, head, loader, dev):
    P, Y = [], []
    for wav, y, *_ in loader:
        P.append(torch.sigmoid(head(model(wav.to(dev))["embedding"])).cpu()); Y.append(y)
    P, Y = torch.cat(P).numpy(), torch.cat(Y).numpy()
    ap = [average_precision_score(Y[:, k], P[:, k]) for k in range(Y.shape[1]) if 0 < Y[:, k].sum() < len(Y)]
    return float(np.mean(ap)) if ap else 0.0


def main(argv=None):
    ap = argparse.ArgumentParser()
    add_model_args(ap)
    ap.add_argument("--classes", required=True)
    ap.add_argument("--manifest_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--clip_s", type=float, default=10.0)
    ap.add_argument("--mix_prob", type=float, default=0.3)
    ap.add_argument("--noise_list", default=None, help="default: <manifest_dir>/noise_files.txt")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    seed_everything(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out_dir, exist_ok=True)
    tax = Taxonomy.from_file(a.classes, AudioSetOntology())
    K, rows = len(tax), [c.idx527 for c in tax.classes]
    model = load_model(a.impl, a.ckpt, a.repo_dir, a.model_import, a.ctor_json, a.ckpt_key).to(dev).eval()
    for p in model.parameters():
        p.requires_grad = False
    fc = model.fc_audioset
    head = nn.Linear(fc.in_features, K).to(dev)
    with torch.no_grad():
        head.weight.copy_(fc.weight[rows]); head.bias.copy_(fc.bias[rows])
    recs = {k: read_jsonl(os.path.join(a.manifest_dir, f"{k}.jsonl")) for k in ("train", "val")}
    noise = a.noise_list or os.path.join(a.manifest_dir, "noise_files.txt")
    aug = {"noise_prob": 0.5, "snr_db": [3, 20], "rir_prob": 0.5, "rt60": [0.2, 1.2], "eq_prob": 0.3, "lowpass_prob": 0.1, "gain_db": [-8, 6]}
    ds = TagDataset(recs["train"], K, 32000, a.clip_s, True, aug, noise if os.path.exists(noise) else None, a.mix_prob)
    dl = DataLoader(ds, a.batch_size, sampler=class_balanced_sampler(recs["train"], K), num_workers=a.workers, drop_last=True,
                    worker_init_fn=worker_init_fn, persistent_workers=a.workers > 0)
    dv = DataLoader(TagDataset(recs["val"], K, 32000, a.clip_s, False), a.batch_size, num_workers=a.workers)
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * len(dl), pct_start=0.1)
    print(f"epoch 0 (zero-shot rows): val mAP {evaluate(model, head, dv, dev):.4f}")
    best = -1.0
    for ep in range(a.epochs):
        head.train(); t0, tot, n = time.time(), 0.0, 0
        for wav, y, *_ in dl:
            wav, y = wav.to(dev), y.to(dev)
            with torch.no_grad():
                emb = model(wav)["embedding"]
            loss = F.binary_cross_entropy_with_logits(head(emb), y)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            tot, n = tot + loss.item(), n + 1
        head.eval(); v = evaluate(model, head, dv, dev)
        print(json.dumps({"epoch": ep + 1, "train_loss": round(tot / max(n, 1), 4), "val_mAP": round(v, 4), "sec": round(time.time() - t0, 1)}))
        if v > best:
            best = v
            torch.save({"head": head.state_dict(), "classes": tax.names}, os.path.join(a.out_dir, "head.pt"))
    print("best val mAP", round(best, 4), "->", os.path.join(a.out_dir, "head.pt"))


if __name__ == "__main__":
    main()
