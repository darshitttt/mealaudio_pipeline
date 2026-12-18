"""Add FSD50K and ESC-50 clips to the tag manifests (train/val only; your own eval.jsonl is never touched).

  # 1) which of YOUR classes do these datasets contain?
  python -m mealaudio.tags.add_datasets --classes configs/classes_v2.txt --manifest_dir data/tags_v2 \
      --fsd50k_dir /data/FSD50K --esc50_dir /data/ESC-50-master --report_only
  # 2) add them (idempotent: previously added fsd50k/esc50 records are replaced)
  python -m mealaudio.tags.add_datasets --classes configs/classes_v2.txt --manifest_dir data/tags_v2 \
      --fsd50k_dir /data/FSD50K --esc50_dir /data/ESC-50-master --fsd_neg_ratio 1.0

FSD50K (clean, mostly single-event clips, AudioSet MIDs): FSD50K.ground_truth/{vocabulary,dev,eval}.csv,
  FSD50K.dev_audio/<fname>.wav, FSD50K.eval_audio/<fname>.wav. dev split train/val -> your train/val; FSD50K eval ->
  <manifest_dir>/eval_fsd50k.jsonl (separate report set).
ESC-50: meta/esc50.csv + audio/. Only categories with an AudioSet MID in your taxonomy get a label; all others are added
  as pure negatives (can opening, mouse click, door knock, clock ... = typical confusers). Folds 1-4 train, fold 5 val.
Clips without any taxonomy label are kept as negatives, capped at --fsd_neg_ratio x (positive clips).
"""
import argparse
import csv
import os
import random
from collections import Counter

from ..common.io import read_jsonl, write_jsonl
from .ontology import AudioSetOntology, Taxonomy

ESC50_TO_MID = {"pouring_water": "/m/07prgkl", "keyboard_typing": "/m/0316dw", "vacuum_cleaner": "/m/0d31p",
                "footsteps": "/m/07pbtc8", "breathing": "/m/0lyf6", "dog": "/m/0bt9lr",
                "door_wood_knock": "/m/07r4wb8", "door_wood_creaks": "/m/02dgv"}      # only used if the MID is in your taxonomy


def rec(path, labels, source, split):
    return {"path": path, "start": 0.0, "dur": None, "labels": sorted(labels), "events": [], "source": source, "split": split}


def load_fsd50k(root, tax, neg_ratio, report, seed=0):
    gt = os.path.join(root, "FSD50K.ground_truth")
    vocab = {}
    with open(os.path.join(gt, "vocabulary.csv"), newline="") as f:
        for row in csv.reader(f):
            mid = next((c for c in row if c.startswith("/")), None)
            if mid:
                vocab[mid] = row[1] if len(row) > 2 else mid
    present = [c for c in tax.classes if c.mid in vocab]
    print(f"[FSD50K] taxonomy classes present in its vocabulary: {len(present)}/{len(tax)}")
    print("   present:", [c.name for c in present])
    print("   missing:", [c.name for c in tax.classes if c.mid not in vocab])
    out = {"train": [], "val": [], "eval": []}
    cnt = Counter()
    for csv_name, audio in (("dev.csv", "FSD50K.dev_audio"), ("eval.csv", "FSD50K.eval_audio")):
        with open(os.path.join(gt, csv_name), newline="") as f:
            for r in csv.DictReader(f):
                labs = {tax.mid2t[m] for m in r["mids"].split(",") if m in tax.mid2t}
                split = "eval" if csv_name == "eval.csv" else ("val" if r.get("split") == "val" else "train")
                p = os.path.join(root, audio, r["fname"] + ".wav")
                out[split].append(rec(p, labs, "fsd50k", split))
                for l in labs:
                    cnt[(split, tax.names[l])] += 1
    for split in out:
        pos = [x for x in out[split] if x["labels"]]
        neg = [x for x in out[split] if not x["labels"]]
        random.Random(seed).shuffle(neg)
        out[split] = pos + neg[: int(neg_ratio * len(pos))]
        print(f"[FSD50K:{split}] positives {len(pos)}, negatives kept {min(len(neg), int(neg_ratio * len(pos)))}/{len(neg)}")
    print("   clips per target class (train+val):", {n: cnt[("train", n)] + cnt[("val", n)] for n in tax.names if cnt[("train", n)] + cnt[("val", n)]})
    return out


def load_esc50(root, tax):
    out = {"train": [], "val": []}
    mapped = Counter()
    with open(os.path.join(root, "meta", "esc50.csv"), newline="") as f:
        for r in csv.DictReader(f):
            mid = ESC50_TO_MID.get(r["category"])
            labs = {tax.mid2t[mid]} if mid in tax.mid2t else set()
            if labs:
                mapped[r["category"]] += 1
            out["val" if r["fold"] == "5" else "train"].append(rec(os.path.join(root, "audio", r["filename"]), labs, "esc50", "val" if r["fold"] == "5" else "train"))
    print(f"[ESC-50] {sum(len(v) for v in out.values())} clips; categories that map to your classes: {dict(mapped)}; the rest are negatives")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--classes", required=True)
    ap.add_argument("--manifest_dir", required=True)
    ap.add_argument("--fsd50k_dir", default=None)
    ap.add_argument("--esc50_dir", default=None)
    ap.add_argument("--fsd_neg_ratio", type=float, default=1.0)
    ap.add_argument("--report_only", action="store_true")
    a = ap.parse_args(argv)
    tax = Taxonomy.from_file(a.classes, AudioSetOntology())
    add = {"train": [], "val": []}
    if a.fsd50k_dir:
        f = load_fsd50k(a.fsd50k_dir, tax, a.fsd_neg_ratio, a.report_only)
        add["train"] += f["train"]; add["val"] += f["val"]
        if not a.report_only:
            write_jsonl(os.path.join(a.manifest_dir, "eval_fsd50k.jsonl"), f["eval"])
    if a.esc50_dir:
        e = load_esc50(a.esc50_dir, tax)
        add["train"] += e["train"]; add["val"] += e["val"]
    if a.report_only:
        return
    for split in ("train", "val"):
        p = os.path.join(a.manifest_dir, f"{split}.jsonl")
        keep = [r for r in read_jsonl(p) if r["source"] not in ("fsd50k", "esc50")]
        write_jsonl(p, keep + add[split])
        print(f"{split}.jsonl: {len(keep)} existing + {len(add[split])} added = {len(keep) + len(add[split])} clips")


if __name__ == "__main__":
    main()
