"""Train the speaker-embedding branch (frozen backbone) with AAM-softmax on VoxCeleb1 + in-domain single-channel data.

  python -m mealaudio.speaker.train --config configs/speaker.yaml [--set train.epochs=20]
"""
import argparse
import json
import math
import os
import time

import torch
from torch.utils.data import DataLoader

from ..common.backbone import Backbone
from ..common.config import load_config, parse_overrides, seed_everything, worker_init_fn
from .data import MultiSource, SessionDataset, VoxCelebDataset
from .model import AAMSoftmax, SpeakerBranch, build_taps


def build_sources(cfg, sr):
    A, crop = cfg.get("augment", {}), cfg["data"]["crop_s"]
    noise = cfg["data"].get("noise_list")
    dss, ws = [], []
    for s in cfg["sources"]:
        if s["type"] == "voxceleb":
            d = VoxCelebDataset(s["list_csv"], sr, crop, A, noise, s.get("babble_prob", 0.2))
        elif s["type"] == "session":
            d = SessionDataset(s["sessions_csv"], s.get("splits"), sr, crop, s.get("min_run_s", 1.5), 10 ** 6, A, noise,
                               s.get("babble_prob", 0.1), True, s.get("holdout_groups"))
        else:
            raise ValueError(s["type"])
        print(f"source {s['type']}: {len(d.spk_names)} speakers, weight {s['weight']}")
        dss.append(d)
        ws.append(s["weight"])
    return dss, ws


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--init", default=None, help="checkpoint to start from (e.g. stage-1 VoxCeleb model)")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, parse_overrides(a.set))
    seed_everything(cfg.get("seed", 0))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    M, T = cfg["model"], cfg["train"]
    os.makedirs(cfg["out_dir"], exist_ok=True)

    bb = Backbone(M["backbone"], sr=M["sr"], n_mels=M["n_mels"]).to(dev)
    dims = build_taps(bb, M["taps"])
    tap_ids = sorted(dims)
    branch = SpeakerBranch(dims, M["n_mels"], M["c"], M["tap_c"], M["emb"]).to(dev)
    print(f"speaker branch: {sum(p.numel() for p in branch.parameters()) / 1e6:.2f}M params, taps {dims}")

    dss, ws = build_sources(cfg, M["sr"])
    ds = MultiSource(dss, ws, T["samples_per_epoch"])
    aam = AAMSoftmax(M["emb"], ds.n_speakers, T["margin"], T["scale"]).to(dev)
    if a.init:  # warm start the branch; classifier is re-created because the speaker set changes
        branch.load_state_dict(torch.load(a.init, map_location=dev)["branch"])
        print("initialised branch from", a.init)
    dl = DataLoader(ds, T["batch_size"], num_workers=T["workers"], drop_last=True, worker_init_fn=worker_init_fn,
                    persistent_workers=T["workers"] > 0, pin_memory=dev == "cuda")

    params = list(branch.parameters()) + list(aam.parameters())
    opt = torch.optim.AdamW(params, lr=T["lr"], weight_decay=T["weight_decay"])
    total = T["epochs"] * len(dl)
    warm = int(0.05 * total)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(warm, 1) if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(total - warm, 1))) * 0.99 + 0.01)
    use_amp = dev == "cuda"
    step = 0
    for ep in range(T["epochs"]):
        branch.train()
        t0, tl, ta, n = time.time(), 0.0, 0.0, 0
        for wav, y in dl:
            wav, y = wav.to(dev), y.to(dev)
            aam.m = T["margin"] * min(1.0, step / max(T.get("margin_warmup_steps", 2000), 1))
            with torch.no_grad(), torch.autocast(device_type=dev, dtype=torch.bfloat16, enabled=use_amp):
                o = bb(wav, taps=tap_ids, return_mel=True)
            with torch.autocast(device_type=dev, dtype=torch.bfloat16, enabled=use_amp):
                e = branch(o["mel"].float(), {k: v.float() for k, v in o["maps"].items()})
            loss, acc = aam(e.float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            sched.step()
            step += 1
            tl, ta, n = tl + loss.item(), ta + acc.item(), n + 1
        print(json.dumps({"epoch": ep, "loss": tl / n, "acc": ta / n, "margin": aam.m, "sec": round(time.time() - t0, 1)}))
        torch.save({"branch": branch.state_dict(), "tap_dims": dims, "model": M, "backbone": M["backbone"]},
                   os.path.join(cfg["out_dir"], "last.pt"))
    print("saved", os.path.join(cfg["out_dir"], "last.pt"))


if __name__ == "__main__":
    main()
