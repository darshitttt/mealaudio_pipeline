"""Build unified JSONL manifests for the tag head from
   (a) AudioSet csv files (YTID,start_seconds,end_seconds,positive_labels) + an audio folder, and
   (b) your meal-related tsv files (audio path, label_machine, label_display [, onset/offset]).

Usage:
  python -m mealaudio.tags.prepare_manifests --classes configs/classes/meal22.txt --out data/tags_v2 \
      --audioset_dir /data/audioset_downloaded --meal_dir /data/meal_strong
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import random
from collections import defaultdict

from .ontology import AudioSetOntology, Taxonomy

AUDIO_EXT = (".wav", ".flac", ".mp3", ".m4a", ".ogg", ".opus")
START_KEYS = ("onset", "start", "start_time", "start_time_seconds", "start_seconds", "begin")
END_KEYS = ("offset", "end", "end_time", "end_time_seconds", "end_seconds")


def _split_labels(s):
    s = s.strip().strip('"')
    return [t.strip().strip('"') for t in s.split(",") if t.strip()]


def _read_audioset_csv(path):
    """Handles the official header style ('# YTID, start_seconds, ...' + quoted label list) and plain csv."""
    rows = []
    with open(path, newline="") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            parts = [p.strip() for p in line.rstrip("\n").split(",", 3)]
            if parts[0].lower() in ("ytid", "# ytid"):
                continue
            rows.append((parts[0], float(parts[1]), float(parts[2]), _split_labels(parts[3])))
    return rows


def _index_audio(audio_dir):
    idx = defaultdict(list)
    for p in glob.glob(os.path.join(audio_dir, "**", "*"), recursive=True):
        if p.lower().endswith(AUDIO_EXT):
            stem = os.path.splitext(os.path.basename(p))[0]
            idx[stem].append(p)
            idx[stem[:11]].append(p)
            if stem.startswith("Y"):
                idx[stem[1:12]].append(p)
    return idx


def _find(idx, ytid, start):
    for key in (ytid, f"{ytid}_{start:g}", f"{ytid}_{int(start)}", f"{ytid}_{int(start * 1000)}"):
        if key in idx:
            c = idx[key]
            tag = str(int(start))
            return next((p for p in c if tag in os.path.basename(p)), c[0])
    return None


def _hash_split(key, val_fraction):
    h = int(hashlib.md5(key.encode()).hexdigest(), 16) % 10000 / 10000
    return "val" if h < val_fraction else "train"


def build_audioset(csv_path, audio_dir, tax, ont, split, val_fraction, neg_ratio, use_offsets, seed):
    idx = _index_audio(audio_dir)
    pos, neg, missing = [], [], 0
    for ytid, s, e, toks in _read_audioset_csv(csv_path):
        p = _find(idx, ytid, s)
        if p is None:
            missing += 1
            continue
        labels = sorted({tax.mid2t[c.mid] for c in (ont.maybe_resolve(t) for t in toks) if c and c.mid in tax.mid2t})
        rec = {"path": p, "start": s if use_offsets else 0.0, "dur": (e - s) if use_offsets else None,
               "labels": labels, "events": [], "source": "audioset"}
        rec["split"] = split if split != "train" else _hash_split(ytid, val_fraction)
        (pos if labels else neg).append(rec)
    random.Random(seed).shuffle(neg)
    keep_neg = neg[: int(neg_ratio * max(len(pos), 1))] if split == "train" else neg[: int(neg_ratio * max(len(pos), 1))]
    print(f"[audioset:{split}] positives={len(pos)} negatives_kept={len(keep_neg)}/{len(neg)} missing_audio={missing}")
    return pos + keep_neg


def build_meal_tsv(tsv_path, tax, ont, split, val_fraction, root=None):
    rows = defaultdict(lambda: {"labels": set(), "events": []})
    unknown = defaultdict(int)
    with open(tsv_path, newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            r = {k.strip().lower(): (v or "").strip() for k, v in r.items()}
            path = r.get("path") or r.get("audio_path") or r.get("filename") or r.get("file")
            if root and not os.path.isabs(path):
                path = os.path.join(root, path)
            c = ont.maybe_resolve(r.get("label_machine", "")) or ont.maybe_resolve(r.get("label_display", ""))
            if c is None or c.mid not in tax.mid2t:
                unknown[r.get("label_display") or r.get("label_machine")] += 1
                _ = rows[path]
                continue
            t = tax.mid2t[c.mid]
            rows[path]["labels"].add(t)
            s = next((r[k] for k in START_KEYS if r.get(k)), None)
            e = next((r[k] for k in END_KEYS if r.get(k)), None)
            if s is not None and e is not None:
                rows[path]["events"].append({"label": t, "onset": float(s), "offset": float(e)})
    recs = []
    for path, d in rows.items():
        sp = split if split != "train" else _hash_split(path, val_fraction)
        recs.append({"path": path, "start": 0.0, "dur": None, "labels": sorted(d["labels"]),
                     "events": d["events"], "source": "meal", "split": sp})
    print(f"[meal:{split}] files={len(recs)} with_event_times={sum(bool(r['events']) for r in recs)} "
          f"skipped_labels_not_in_taxonomy={dict(unknown)}")
    return recs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--classes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--audioset_dir", help="dir with balanced_train_segments_downloaded.csv, eval_segments_downloaded.csv, audio/")
    ap.add_argument("--audioset_train_csv", default="balanced_train_segments_downloaded.csv")
    ap.add_argument("--audioset_eval_csv", default="eval_segments_downloaded.csv")
    ap.add_argument("--meal_dir", help="dir with train_strong.tsv / eval_strong.tsv")
    ap.add_argument("--meal_audio_root", default=None, help="prefix for relative audio paths in the tsv files")
    ap.add_argument("--val_fraction", type=float, default=0.05)
    ap.add_argument("--neg_ratio", type=float, default=0.5, help="kept negatives (no taxonomy class) per positive clip")
    ap.add_argument("--use_segment_offsets", action="store_true",
                    help="set if your audio files are full videos rather than already-cropped 10 s clips")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    ont = AudioSetOntology()
    tax = Taxonomy.from_file(a.classes, ont)
    os.makedirs(a.out, exist_ok=True)
    out = {"train": [], "val": [], "eval": []}

    if a.audioset_dir:
        ad = os.path.join(a.audioset_dir, "audio")
        for csv_name, split in ((a.audioset_train_csv, "train"), (a.audioset_eval_csv, "eval")):
            for r in build_audioset(os.path.join(a.audioset_dir, csv_name), ad if os.path.isdir(ad) else a.audioset_dir,
                                    tax, ont, split, a.val_fraction, a.neg_ratio, a.use_segment_offsets, a.seed):
                out[r["split"]].append(r)
    if a.meal_dir:
        for name, split in (("train_strong.tsv", "train"), ("eval_strong.tsv", "eval")):
            for r in build_meal_tsv(os.path.join(a.meal_dir, name), tax, ont, split, a.val_fraction, a.meal_audio_root):
                out[r["split"]].append(r)

    for k, recs in out.items():
        with open(os.path.join(a.out, f"{k}.jsonl"), "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        counts = defaultdict(int)
        for r in recs:
            for l in r["labels"]:
                counts[tax.names[l]] += 1
        print(f"{k}: {len(recs)} clips; per-class positives: {dict(sorted(counts.items(), key=lambda x: -x[1]))}")
    with open(os.path.join(a.out, "classes.json"), "w") as f:
        json.dump([{"idx527": c.idx527, "mid": c.mid, "name": c.name, "group": c.group} for c in tax.classes], f, indent=1)

    with open(os.path.join(a.out, "noise_files.txt"), "w") as f:  # clips without speech: reusable as background noise
        sp = tax.speech_index()
        n = 0
        for r in out["train"]:
            if sp not in r["labels"] and r["source"] == "audioset" and r["labels"]:
                f.write(r["path"] + "\n")
                n += 1
        print(f"noise_files.txt: {n} non-speech clips")


if __name__ == "__main__":
    main()
