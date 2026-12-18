"""Level-only baseline: how well does LOUDNESS alone separate meal from no-meal inside each group?

  python -m mealaudio.episode.level_baseline --labels labels/labels_matched.csv --out_dir runs/level_baseline

If a classifier on the sound level (no tag model at all) reaches a similar within-group AUC as your tag-based models, those models are mostly
detecting 'activity near the microphone' (your matched labels contrast near dining audio with the faint kitchen phase heard from the dining room),
not eating. The tag-based model should beat this baseline clearly. Torch-free; per-file RMS series are cached in --out_dir (resumable).
"""
import argparse
import os
import warnings

import numpy as np
import soundfile as sf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from ..common.io import file_id
from ..common.labels import is_meal, read_labels

warnings.filterwarnings("ignore")


def rms_series(path, cache):
    if os.path.exists(cache):
        return np.load(cache)
    out = []
    with sf.SoundFile(path) as f:
        for blk in f.blocks(blocksize=f.samplerate, dtype="float32", always_2d=True):
            x = blk.mean(1)
            out.append(20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-9))
    np.save(cache, np.array(out, np.float32))
    return np.array(out, np.float32)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--win_s", type=float, default=180.0)
    ap.add_argument("--stride_s", type=float, default=60.0)
    a = ap.parse_args(argv)
    os.makedirs(a.out_dir, exist_ok=True)
    win, stride = int(a.win_s), int(a.stride_s)          # 1 s blocks
    cache, X, y, grp = {}, [], [], []
    for r in read_labels(a.labels):
        p = r["audio_path"]
        if p not in cache:
            cache[p] = rms_series(p, os.path.join(a.out_dir, file_id(p) + ".rms.npy"))
        s = cache[p]
        fs = int(float(r.get("start_s") or 0)); fe = int(float(r["end_s"])) if r.get("end_s") else len(s)
        s = s[fs:fe]
        for i in range(0 if len(s) < win else 1 + (len(s) - win) // stride):
            w = s[i * stride: i * stride + win]
            X.append([np.median(w), np.percentile(w, 10), np.percentile(w, 90), w.std()]); y.append(is_meal(r["label"])); grp.append(r.get("group") or p)
    X, y, grp = np.array(X), np.array(y), np.array([str(g) for g in grp], dtype=object)
    mixed = [g for g in sorted(set(grp)) if len(set(y[grp == g])) == 2]
    print(f"{len(y)} windows; groups with both classes: {mixed}")
    print("\nraw median level (dB) as a score, AUC inside each group (0.5 = no information, >0.5 = meal louder):")
    for g in mixed:
        print(f"  {g:12s} AUC {roc_auc_score(y[grp == g], X[grp == g, 0]):.3f}   mean level meal {X[(grp == g) & (y == 1), 0].mean():.1f} dB, no-meal {X[(grp == g) & (y == 0), 0].mean():.1f} dB")
    print("\nleave-one-group-out logistic regression on 4 level features (median, p10, p90, std), AUC inside the held-out group:")
    res = {}
    for g in mixed:
        tr = grp != g
        sc = StandardScaler().fit(X[tr])
        m = LogisticRegression(class_weight="balanced", max_iter=1000).fit(sc.transform(X[tr]), y[tr])
        res[g] = roc_auc_score(y[grp == g], m.predict_proba(sc.transform(X[grp == g]))[:, 1])
        print(f"  {g:12s} AUC {res[g]:.3f}")
    print(f"\nmean within-group AUC of the level-only baseline: {np.mean(list(res.values())):.3f}  (compare with compare_models; the tag-based result should be clearly higher)")


if __name__ == "__main__":
    main()
