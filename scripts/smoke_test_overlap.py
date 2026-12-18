"""End-to-end smoke test on synthetic data (CPU, ~2-5 min). Verifies the whole pipeline wiring, NOT model quality.

  python scripts/smoke_test.py [--keep]
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rng = np.random.default_rng(0)


def run(*args):
    print("\n$", " ".join(args))
    subprocess.run([sys.executable, "-m", *args], check=True, cwd=ROOT)


def voice(f0, dur, sr=16000):
    t = np.arange(int(dur * sr)) / sr
    x = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 12)) * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t))
    return (0.2 * x / np.abs(x).max()).astype(np.float32)


def noise(dur, sr=16000, amp=0.1):
    return (amp * rng.standard_normal(int(dur * sr))).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()
    tmp = tempfile.mkdtemp(prefix="mealaudio_smoke_")
    print("workdir", tmp)
    sr = 16000

    # ---------------- AudioSet-like data (labels as indices) + meal tsv
    ad = os.path.join(tmp, "audioset"); os.makedirs(os.path.join(ad, "audio"))
    rows = []
    for i in range(24):
        yt = f"abcdefghi{i:02d}"[:11]
        lab = [[0], [365], [364, 0], [500]][i % 4]          # Speech / cutlery / dishes+speech / (not in taxonomy)
        x = noise(4, sr, 0.05)
        if 0 in lab: x = x + voice(120 + 20 * i, 4)
        if 365 in lab or 364 in lab: x[::4000] += 0.5
        sf.write(os.path.join(ad, "audio", f"{yt}.wav"), x, sr)
        rows.append(f'{yt}, 0.0, 4.0, "{",".join(map(str, lab))}"')
    for name in ("balanced_train_segments_downloaded.csv", "eval_segments_downloaded.csv"):
        with open(os.path.join(ad, name), "w") as f:
            f.write("# YTID, start_seconds, end_seconds, positive_labels\n" + "\n".join(rows if "train" in name else rows[:8]) + "\n")
    md = os.path.join(tmp, "meal"); os.makedirs(md)
    for split in ("train", "eval"):
        with open(os.path.join(md, f"{split}_strong.tsv"), "w") as f:
            f.write("path\tlabel_machine\tlabel_display\tonset\toffset\n")
            for i in range(6):
                p = os.path.join(md, f"{split}_{i}.wav")
                x = noise(4, sr, 0.02); x[16000:20000] += noise(0.25, sr, 0.6)
                sf.write(p, x, sr)
                f.write(f"{p}\t/m/023pjk\tCutlery, silverware\t1.0\t1.25\n")

    # ---------------- 1) tag head
    td = os.path.join(tmp, "tags"); tr = os.path.join(tmp, "runs_tags")
    run("mealaudio.tags.prepare_manifests", "--classes", "configs/classes/meal22.txt", "--out", td,
        "--audioset_dir", ad, "--meal_dir", md, "--val_fraction", "0.2", "--neg_ratio", "1.0")
    run("mealaudio.tags.train", "--config", "configs/tags/mn10.yaml", "--set", f"out_dir={tr}", f"data.manifest_dir={td}",
        "train.epochs=2", "train.batch_size=4", "train.workers=0", "data.clip_s=4.0", "data.mix_prob=0.5")
    run("mealaudio.tags.evaluate", "--ckpt", os.path.join(tr, "best.pt"), "--manifest", os.path.join(td, "eval.jsonl"),
        "--clip_s", "4", "--window_s", "1.5", "--hop_s", "0.75", "--batch_size", "4", "--workers", "0")

    # ---------------- 2) speaker branch: VoxCeleb-like list + 'meeting' sessions with RTTM
    vd = os.path.join(tmp, "vox", "wav"); rows = []
    for s in range(5):
        for v in range(2):
            p = os.path.join(vd, f"id1{s:04d}", f"vid{v}", "00001.wav"); os.makedirs(os.path.dirname(p), exist_ok=True)
            sf.write(p, voice(100 + 35 * s, 6) + noise(6, sr, 0.01), sr)
            rows.append((p, f"id1{s:04d}"))
    vlist = os.path.join(tmp, "vox.csv")
    with open(vlist, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["path", "speaker"]); w.writerows(rows)

    sd = os.path.join(tmp, "sess"); os.makedirs(sd); srows = []
    for k, split in enumerate(["dev", "dev", "eval"]):
        turns, x = [], []
        t = 0.0
        for j in range(8):
            spk = (j + k) % 3
            d = 3.0
            seg = voice(110 + 45 * spk, d) + noise(d, sr, 0.01)
            if j in (2, 5):  # overlapped second speaker for the whole turn
                seg = seg + voice(110 + 45 * ((spk + 1) % 3), d); turns.append((t, t + d, f"P{(spk + 1) % 3}"))
            x.append(seg); turns.append((t, t + d, f"P{spk}")); t += d
            x.append(noise(1.0, sr, 0.01)); t += 1.0
        p = os.path.join(sd, f"s{k}.wav"); sf.write(p, np.concatenate(x), sr)
        r = os.path.join(sd, f"s{k}.rttm")
        with open(r, "w") as f:
            for s_, e_, spk in turns:
                f.write(f"SPEAKER s{k} 1 {s_:.3f} {e_ - s_:.3f} <NA> <NA> {spk} <NA> <NA>\n")
        srows.append({"session_id": f"s{k}", "group_id": f"g{k}", "audio_path": p, "rttm_path": r, "split": split})
    scsv = os.path.join(sd, "sessions.csv")
    with open(scsv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(srows[0])); w.writeheader(); w.writerows(srows)

    sr_dir = os.path.join(tmp, "runs_spk")
    run("mealaudio.speaker.train", "--config", "configs/speaker/speaker.yaml", "--set", f"out_dir={sr_dir}",
        "data.crop_s=2.0", f"data.noise_list={os.path.join(td, 'noise_files.txt')}",
        "train.epochs=2", "train.samples_per_epoch=32", "train.batch_size=8", "train.workers=0",
        f"sources=[{{type: voxceleb, list_csv: {vlist}, weight: 0.5}}, "
        f"{{type: session, sessions_csv: {scsv}, splits: [dev], weight: 0.5, min_run_s: 1.5}}]")
    ov_dir = os.path.join(tmp, "runs_ov")
    run("mealaudio.speaker.overlap_train", "--config", "configs/speaker/overlap.yaml", "--set", f"out_dir={ov_dir}",
        f"data.sessions=[{scsv}]", "data.splits=[dev]", "data.holdout_groups=[g1]", "data.crop_s=3.2",
        f"data.noise_list={os.path.join(td, 'noise_files.txt')}", "train.epochs=2", "train.samples_per_epoch=32",
        "train.batch_size=8", "train.workers=0")
    run("mealaudio.speaker.overlap_eval", "--ckpt", os.path.join(ov_dir, "best.pt"), "--sessions", scsv,
        "--tune_groups", "g1", "--eval_split", "eval")
    run("mealaudio.speaker.diarize", "--spk_ckpt", os.path.join(sr_dir, "last.pt"),
        "--tag_ckpt", os.path.join(tr, "best.pt"), "--sessions", scsv, "--tune_split", "dev", "--eval_split", "eval",
        "--vad", "tag", "--thresholds", "0.3", "0.6", "0.9", "--out", os.path.join(tmp, "diar.json"))
    print("\nSMOKE TEST PASSED. Result:", json.load(open(os.path.join(tmp, "diar.json")))["eval"].keys())
    if not a.keep:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
