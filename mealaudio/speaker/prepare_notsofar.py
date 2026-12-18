"""NOTSOFAR-1 -> sessions.csv + RTTM using single-channel (sc_*) device streams only.

  python -m mealaudio.speaker.prepare_notsofar --root /data/NOTSOFAR/dev_set --split dev --out data/speaker/notsofar \
         [--audio_glob 'devices/sc_*/*.wav'] [--max_devices 1]

A meeting folder is any directory containing gt_transcription.json. Entries need a speaker id and start/end times
(keys tried: speaker_id|speaker ; start_time|begin_time|start ; end_time|end). The same RTTM is shared by all
single-channel devices of a meeting; group_id = meeting id, so speakers of different meetings are never merged.
If the glob finds nothing the script prints the folder tree of the first meeting so you can adapt --audio_glob.
"""
import argparse
import csv
import glob
import json
import os

from .data import write_rttm

SK, BK, EK = ("speaker_id", "speaker", "spk"), ("start_time", "begin_time", "start", "begin"), ("end_time", "end")


def first(d, keys):
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    raise KeyError(f"none of {keys} in {list(d)}")


def load_segments(path):
    data = json.load(open(path))
    if isinstance(data, dict):  # tolerate {"utterances": [...]} style wrappers
        data = next(v for v in data.values() if isinstance(v, list))
    segs = []
    for u in data:
        s, e = float(first(u, BK)), float(first(u, EK))
        if e > s:
            segs.append((s, e, str(first(u, SK))))
    return segs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", required=True, help="label stored in sessions.csv, e.g. dev / eval")
    ap.add_argument("--audio_glob", default="**/*.wav")
    ap.add_argument("--include", default="sc_", help="comma-separated substrings; wav relative path must contain one ('' = any)")
    ap.add_argument("--exclude", default="close_talk,mc_", help="comma-separated substrings to drop")
    ap.add_argument("--max_devices", type=int, default=1, help="single-channel devices used per meeting (0 = all)")
    ap.add_argument("--append", action="store_true", help="append to an existing sessions.csv")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    gts = sorted(glob.glob(os.path.join(a.root, "**", "gt_transcription.json"), recursive=True))
    print(f"{len(gts)} meetings found under {a.root}")
    rows = []
    for gt in gts:
        mdir = os.path.dirname(gt)
        mid = os.path.basename(mdir)
        #wavs = sorted(glob.glob(os.path.join(mdir, a.audio_glob)))
        inc = [s for s in a.include.split(",") if s]
        exc = [s for s in a.exclude.split(",") if s]
        rel = lambda w: os.path.relpath(w, mdir).lower()
        wavs = sorted(w for w in glob.glob(os.path.join(mdir, a.audio_glob), recursive=True) if (not inc or any(s in rel(w) for s in inc)) and not any(s in rel(w) for s in exc))
        if not wavs:
            if not rows:
                print(f"no audio matched '{a.audio_glob}' in {mdir}. Folder content:")
                for p in sorted(glob.glob(os.path.join(mdir, "**", "*"), recursive=True))[:40]:
                    print("   ", os.path.relpath(p, mdir))
            continue
        segs = load_segments(gt)
        rttm = os.path.join(a.out, f"notsofar_{a.split}_{mid}.rttm")
        write_rttm(rttm, mid, segs)
        for k, w in enumerate(wavs if a.max_devices == 0 else wavs[: a.max_devices]):
            dev = os.path.basename(os.path.dirname(w))
            rows.append({"session_id": f"notsofar_{a.split}_{mid}_{dev}_{k}", "group_id": f"notsofar_{a.split}_{mid}",
                         "audio_path": w, "rttm_path": rttm, "split": a.split})
    path = os.path.join(a.out, "sessions.csv")
    mode = "a" if a.append and os.path.exists(path) else "w"
    with open(path, mode, newline="") as f:
        w = csv.DictWriter(f, fieldnames=["session_id", "group_id", "audio_path", "rttm_path", "split"])
        if mode == "w":
            w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} sessions written to {path}")


if __name__ == "__main__":
    main()
