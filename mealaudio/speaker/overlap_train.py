"""Train the binary overlap head.   python -m mealaudio.speaker.overlap_train --config configs/overlap.yaml"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio.functional as AF
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader

from ..common.backbone import Backbone
from ..common.config import load_config, parse_overrides, seed_everything, worker_init_fn
from .model import build_taps
from .overlap import OverlapDataset, load_sessions, session_arrays
from .overlap_model import OverlapHead


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args(argv)
    cfg = load_config(a.config, parse_overrides(a.set))
    seed_everything(cfg.get("seed", 0))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    M, D, T = cfg["model"], cfg["data"], cfg["train"]
    os.makedirs(cfg["out_dir"], exist_ok=True)

    bb = Backbone(M["backbone"], sr=M["sr"], n_mels=M["n_mels"]).to(dev)
    dims = build_taps(bb, M["taps"])
    head = OverlapHead(dims, M["c"]).to(dev)
    print(f"overlap head: {sum(p.numel() for p in head.parameters()) / 1e6:.2f}M params, taps {dims}")
    dataset_weights=D.get("dataset_weights")
    hold = set(D.get("holdout_groups") or [])
    tr = load_sessions(D["sessions"], D.get("splits"), exclude_groups=hold)
    va = load_sessions(D["sessions"], D.get("splits"), groups=hold, max_s=D.get("val_max_s")) if hold else []
    ov_s = sum(sum(b - a for a, b in s["runs"]) for s in tr)
    tot_s = sum(s["dur"] for s in tr)
    print(f"train sessions {len(tr)} ({tot_s / 3600:.1f} h, overlap {100 * ov_s / tot_s:.1f}% of time), val sessions {len(va)}")
    ds = OverlapDataset(tr, D["data_sr"], D["crop_s"], D["p_overlap_crop"], T["samples_per_epoch"], cfg.get("augment"),
                        D.get("noise_list"), dataset_weights)
    dl = DataLoader(ds, T["batch_size"], num_workers=T["workers"], drop_last=True, worker_init_fn=worker_init_fn,
                    persistent_workers=T["workers"] > 0, pin_memory=dev == "cuda")
    opt = torch.optim.AdamW(head.parameters(), lr=T["lr"], weight_decay=T["weight_decay"])
    total = T["epochs"] * len(dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=T["lr"], total_steps=total, pct_start=0.1)
    posw = torch.tensor(T.get("pos_weight", 1.0), device=dev)
    use_amp = dev == "cuda"
    best = -1.0
    path = os.path.join(cfg["out_dir"], "best.pt")

    def save():
        torch.save({"head": head.state_dict(), "tap_dims": dims, "model": M, "cfg": cfg}, path)

    for ep in range(T["epochs"]):
        head.train()
        t0, tl, n = time.time(), 0.0, 0
        for wav, y in dl:
            wav, y = wav.to(dev), y.to(dev)
            if D["data_sr"] != M["sr"]:
                wav = AF.resample(wav, D["data_sr"], M["sr"])
            with torch.no_grad(), torch.autocast(device_type=dev, dtype=torch.bfloat16, enabled=use_amp):
                o = bb(wav, taps=head.tap_ids)
            with torch.autocast(device_type=dev, dtype=torch.bfloat16, enabled=use_amp):
                logit = head({k: v.float() for k, v in o["maps"].items()})
            tgt = F.adaptive_avg_pool1d(y[:, None], logit.shape[-1])[:, 0]       # soft target = overlapped fraction
            loss = F.binary_cross_entropy_with_logits(logit.float(), tgt, pos_weight=posw)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 5.0)
            opt.step()
            sched.step()
            tl, n = tl + loss.item(), n + 1
        rec = {"epoch": ep, "loss": tl / n, "sec": round(time.time() - t0, 1)}
        if va:
            head.eval()
            arr = [session_arrays(s, bb, head, D["crop_s"], D["crop_s"] / 2, dev, D["data_sr"]) for s in va]
            P, Y = np.concatenate([x[0] for x in arr]), np.concatenate([x[1] for x in arr])
            rec["val_AP"] = float(average_precision_score(Y, P)) if Y.any() else float("nan")
            if rec["val_AP"] > best:
                best = rec["val_AP"]
                save()
        else:
            save()
        print(json.dumps(rec))
    print("saved", path)


if __name__ == "__main__":
    main()
