"""DiPCo -> sessions.csv + RTTM, using ONE far-field single-channel stream per session.

  python -m mealaudio.speaker.prepare_dipco --root /data/DiPCo --out data/speaker/dipco --device U01 --channel CH1

Expected (official) layout:  <root>/audio/{dev,eval}/S02_U01.CH1.wav , <root>/transcriptions/{dev,eval}/S02.json
Each transcription entry has 'speaker_id', and start_time / end_time as dicts keyed by device ('U01', ..., 'close-talk'?)
holding 'H:MM:SS.ss' strings. The time keyed by the chosen device is used (devices are not perfectly synchronised).
If your splits are called train/eval instead of dev/eval, pass --splits train eval.
"""
import argparse
import csv
import glob
import json
import os

from .data import write_rttm


def parse_time(v) -> float:
    if isinstance(v, (int, float)):
        return float(v)
    parts = str(v).split(":")
    t = 0.0
    for p in parts:
        t = t * 60 + float(p)
    return t


def pick(d, device):
    if isinstance(d, dict):
        for k in (device, "original", "close-talk", "close_talk"):
            if k in d:
                return d[k]
        return next(iter(d.values()))
    return d


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", nargs="+", default=["dev", "eval"])
    ap.add_argument("--device", default="U01", help="far-field array to use as the single-channel stream")
    ap.add_argument("--channel", default="CH1")
    ap.add_argument("--split_rename", nargs="*", default=[], help="e.g. dev=train  -> call the dev split 'train'")
    a = ap.parse_args(argv)
    rename = dict(x.split("=") for x in a.split_rename)
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for split in a.splits:
        for tj in sorted(glob.glob(os.path.join(a.root, "transcriptions", split, "*.json"))):
            sess = os.path.splitext(os.path.basename(tj))[0]
            cand = glob.glob(os.path.join(a.root, "audio", split, f"{sess}_{a.device}.{a.channel}.wav")) + \
                   glob.glob(os.path.join(a.root, "audio", split, f"{sess}_{a.device}*{a.channel}*.wav"))
            if not cand:
                print(f"[skip] {sess}: no audio for {a.device}.{a.channel} in {split}")
                continue
            segs = []
            for u in json.load(open(tj)):
                s, e = parse_time(pick(u["start_time"], a.device)), parse_time(pick(u["end_time"], a.device))
                if e > s:
                    segs.append((s, e, str(u["speaker_id"])))
            rttm = os.path.join(a.out, f"dipco_{sess}.rttm")
            write_rttm(rttm, sess, segs)
            rows.append({"session_id": f"dipco_{sess}", "group_id": f"dipco_{sess}", "audio_path": cand[0],
                         "rttm_path": rttm, "split": rename.get(split, split)})
    with open(os.path.join(a.out, "sessions.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["session_id", "group_id", "audio_path", "rttm_path", "split"])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} sessions -> {a.out}/sessions.csv")


if __name__ == "__main__":
    main()
