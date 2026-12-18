"""Train the tag head on the frozen EfficientAT backbone.

  python -m mealaudio.tags.train --config configs/tags/mn10.yaml [--set train.epochs=30 ...]
"""
import argparse
import json
import math
import os
import time
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ..common.backbone import Backbone
from ..common.config import load_config, parse_overrides, seed_everything
from ..common.io import read_jsonl
from .data import TagDataset, class_balanced_sampler
from .evaluate import collect, metrics
from .model import TagModel
from .ontology import Taxonomy


def bce_or_focal(logits, y, kind="bce", gamma=2.0, pos_weight=None):
    if kind == "focal":
        p = torch.sigmoid(logits)
        ce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
        pt = p * y + (1 - p) * (1 - y)
        return (ce * (1 - pt) ** gamma).mean()
    return F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args(argv)
    cfg = load_config(a.config, parse_overrides(a.set))
    seed_everything(cfg.get("seed", 0))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    T, D, M = cfg["train"], cfg["data"], cfg["model"]
    out = cfg["out_dir"]
    os.makedirs(out, exist_ok=True)

    tax = Taxonomy.from_file(cfg["classes_file"])
    K = len(tax)
    recs = {k: read_jsonl(os.path.join(D["manifest_dir"], f"{k}.jsonl")) for k in ("train", "val", "eval")}
    print({k: len(v) for k, v in recs.items()}, "classes:", K)

    bb = Backbone(M["backbone"], sr=M["sr"], n_mels=M["n_mels"], mel_aug=M.get("mel_aug", False),
                  freqm=M.get("freqm", 0), timem=M.get("timem", 0))
    model = TagModel(bb, K, hidden=M["hidden"], dropout=M["dropout"], rows_527=[c.idx527 for c in tax.classes],
                     init_from_pretrained=M.get("init_from_pretrained", True)).to(dev)
    params = [p for p in model.head.parameters()]
    print(f"trainable params: {sum(p.numel() for p in params) / 1e6:.2f}M (backbone frozen: "
          f"{sum(p.numel() for p in bb.parameters()) / 1e6:.2f}M)")

    noise_list = D.get("noise_list") or os.path.join(D["manifest_dir"], "noise_files.txt")
    ds_tr = TagDataset(recs["train"], K, M["sr"], D["clip_s"], True, D.get("augment"), noise_list, D.get("mix_prob", 0.0))
    mk = lambda r: DataLoader(TagDataset(r, K, M["sr"], D["clip_s"], False), T["batch_size"], num_workers=T["workers"])
    sampler = class_balanced_sampler(recs["train"], K, D.get("sampler_power", 0.5)) if D.get("balanced_sampler", True) else None
    dl_tr = DataLoader(ds_tr, T["batch_size"], sampler=sampler, shuffle=sampler is None, num_workers=T["workers"],
                       drop_last=True, persistent_workers=T["workers"] > 0, pin_memory=dev == "cuda")

    #opt = torch.optim.AdamW(params, lr=T["lr"], weight_decay=T["weight_decay"])
    mix = [model.head.mix]
    rest = [p for n, p in model.head.named_parameters() if n != "mix"]
    opt = torch.optim.AdamW([{"params": rest},
                            {"params": mix, "lr": T["lr"] * T.get("mix_lr_mult", 100), "weight_decay": 0.0}],
                        lr=T["lr"], weight_decay=T["weight_decay"])
    steps = T["epochs"] * len(dl_tr)
    warm = int(T.get("warmup_frac", 0.05) * steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(warm, 1) if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(steps - warm, 1))))
    use_amp = dev == "cuda"
    best, history = -1.0, []
    ckpt_path = os.path.join(out, "best.pt")

    def save(thresholds=None):
        torch.save({"head": model.head.state_dict(), "backbone": M["backbone"], "sr": M["sr"], "n_mels": M["n_mels"],
                    "hidden": M["hidden"], "classes": [vars(c) for c in tax.classes],
                    "thresholds": thresholds if thresholds is not None else [0.5] * K, "cfg": cfg}, ckpt_path)

    for ep in range(T["epochs"]):
        model.train()
        model.backbone.eval()
        t0, tot, n = time.time(), 0.0, 0
        for wav, y, ft, fm in dl_tr:
            wav, y, ft, fm = wav.to(dev), y.to(dev), ft.to(dev), fm.to(dev)
            
            L = int(random.choice(T.get("crop_choices_s", [2, 4, 10])) * M["sr"])
            if L < wav.shape[-1]:
                s = random.randint(0, wav.shape[-1] - L); wav = wav[..., s:s + L]
                s100, L100 = s * 100 // M["sr"], L * 100 // M["sr"]; ft = ft[..., s100:s100 + L100]
                strong = fm > 0                      # files with real event times: relabel from the crop
                y = torch.where(strong[:, None], ft.amax(-1), y)
            
            with torch.autocast(device_type=dev, dtype=torch.bfloat16, enabled=use_amp):
                clip, frame = model(wav)
            loss = bce_or_focal(clip.float(), y, T.get("loss", "bce"), T.get("focal_gamma", 2.0))
            if T.get("frame_loss_weight", 0.0) > 0 and fm.sum() > 0:
                tgt = F.adaptive_max_pool1d(ft, frame.shape[-1])
                fl = F.binary_cross_entropy_with_logits(frame.float(), tgt, reduction="none").mean((1, 2))
                loss = loss + T["frame_loss_weight"] * (fl * fm).sum() / fm.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, T.get("grad_clip", 5.0))
            opt.step()
            sched.step()
            tot += loss.item() * len(wav)
            n += len(wav)
        rec = {"epoch": ep, "train_loss": tot / max(n, 1), "lr": sched.get_last_lr()[0], "sec": time.time() - t0}
        if recs["val"]:
            P, Y = collect(model, mk(recs["val"]), dev)
            r = metrics(P, Y, tax.names)
            rec.update(val_mAP=r["mAP"], val_macro_F1=r["macro_F1"])
            if r["mAP"] > best:
                best = r["mAP"]
                save(r["thresholds_best_f1"])
        else:
            save()
        history.append(rec)
        print(json.dumps(rec))
        json.dump(history, open(os.path.join(out, "history.json"), "w"), indent=1)

    # ---- final: reload best, report on val (thresholds tuned here) and eval (thresholds applied, never tuned)
    ck = torch.load(ckpt_path, map_location="cpu")
    model.head.load_state_dict(ck["head"])
    final, thr_by_mode = {}, {}
    for split in ("val", "eval"):          # val first, so its thresholds exist when eval runs
        if not recs[split]:
            continue
        for tag, kw in (("clip10s", {}), ("win2s", {"window_s": 2.0, "hop_s": 1.0})):
            P, Y = collect(model, mk(recs[split]), dev, sr=M["sr"], **kw)
            if split == "val":
                thr_by_mode[tag] = np.array(metrics(P, Y, tax.names)["thresholds_best_f1"])
            r = metrics(P, Y, tax.names, thr_by_mode[tag])
            final[f"{split}/{tag}"] = {k: r[k] for k in ("mAP", "macro_F1", "AP", "F1")}
            print(f"{split}/{tag}: mAP={r['mAP']:.4f} macroF1={r['macro_F1']:.4f}")
    json.dump(final, open(os.path.join(out, "metrics.json"), "w"), indent=1)
    json.dump({"names": tax.names, **{f"thresholds_{k}": v.tolist() for k, v in thr_by_mode.items()}},
              open(os.path.join(out, "thresholds.json"), "w"), indent=1)
    ck["thresholds"] = thr_by_mode["win2s"].tolist()     # best.pt now carries the 2 s-window thresholds
    torch.save(ck, ckpt_path)


if __name__ == "__main__":
    main()
