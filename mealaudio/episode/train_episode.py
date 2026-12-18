"""Train the meal / no-meal episode classifier on top of the tag model's per-second probabilities.

  python -m mealaudio.episode.train_episode --labels labels/labels_matched.csv --series_dir data/episodes/series_mn10 \
      --export_dir exports/tags_mn10 --out_dir runs/episode_mn10 --k 10

Steps: windows (win_s every stride_s) -> candidate features (frac/mean/events per class) -> grouped cross-validation
with feature selection INSIDE every fold (L1 logistic path -> top-k) -> out-of-fold probabilities -> decision threshold and
streaming post-processing tuned on them -> final fit on everything -> meal_model.json (copy to the app's assets).
Reports are honest only if `group` in labels.csv separates days/households (windows of one recording are highly correlated).

Post-processing search (--post_grid / --post_select):
  grid    compact: smooth_n {1,3}, min_on {2,3}, min_off {2,3}                 (default; latest version)
          wide   : smooth_n {1,3,5}, min_on {1,2,3}, min_off {1,2,3,5}           (the earlier 'episode_v2' version)
  select  fe_cap : settings with <= --max_false_per_hour false episodes/h of no-meal audio first, best balanced accuracy among
                   them (if none qualifies: fewest false episodes)                (default; latest version)
          bacc   : best balanced accuracy, fewer false episodes/h as tie-break   (the earlier 'episode_v2' version)
"""
import argparse
import csv
import json
import itertools
import os
import warnings
from collections import defaultdict

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from ..common.labels import is_meal, read_labels, segment_frames
from .features import candidate_names, parse_feat, series_windows
from .series import check_series, series_index
from .stream import Post, run_post

warnings.filterwarnings("ignore", module="sklearn")   # penalty= deprecation noise across sklearn versions


# ------------------------------------------------------------------ data
def load_windows(a, classes, thr, win_f, stride_f, hop_s):
    idx = series_index(a.series_dir)
    X, y, grp, rows, skipped = [], [], [], [], 0
    for r in read_labels(a.labels):
        if r["audio_path"] not in idx:
            print(f"[skip] no series for {r['audio_path']}"); skipped += 1; continue
        S = np.load(idx[r["audio_path"]])
        fs, fe = segment_frames(r, hop_s, len(S))
        Xr = series_windows(S, thr, win_f, stride_f, hop_s, fs, fe)
        if len(Xr) == 0:
            print(f"[skip] {r['audio_path']} [{fs}:{fe}] shorter than one {win_f * hop_s:.0f} s window"); skipped += 1; continue
        lab = is_meal(r["label"])
        rows.append({"path": r["audio_path"], "label": lab, "group": (r.get("group") or r["audio_path"]),
                     "subtype": r.get("subtype") or "", "a": len(y), "b": len(y) + len(Xr)})
        X.append(Xr); y += [lab] * len(Xr); grp += [rows[-1]["group"]] * len(Xr)
    assert X, "no usable recordings"
    return np.vstack(X), np.array(y), np.array(grp), rows


# ------------------------------------------------------------------ model fitting
def select_features(Z, y, k, w, names=None, one_per_class=True):
    """L1-logistic path: smallest regularisation strength that leaves >= k non-zero coefficients; returns <= k indices.
    one_per_class: keep only the strongest of frac/mean/events for each class (diverse, easier to read, fewer redundant features)."""
    best = None
    for C in np.logspace(-3, 1.5, 28):
        lr = LogisticRegression(penalty="l1", solver="liblinear", C=C, class_weight="balanced", max_iter=300)
        lr.fit(Z, y, sample_weight=w)
        coef = np.abs(lr.coef_[0])
        best = coef
        if (coef > 0).sum() >= k * (3 if one_per_class else 1):
            break
    out, seen = [], set()
    for i in np.argsort(-best):
        if best[i] <= 0 or len(out) >= k:
            break
        cls = names[i].split("::", 1)[1] if (one_per_class and names) else None
        if cls is not None and cls in seen:
            continue
        seen.add(cls)
        out.append(int(i))
    return out or [int(i) for i in np.argsort(-np.abs(np.corrcoef(Z.T, y)[-1, :-1]))[:k]]


def fit(X, y, w, k, C, forced=None, names=None, one_per_class=True):
    sc0 = StandardScaler().fit(X)
    idx = forced if forced is not None else select_features(sc0.transform(X), y, k, w, names, one_per_class)
    sc = StandardScaler().fit(X[:, idx])
    lr = LogisticRegression(C=C, class_weight="balanced", max_iter=3000).fit(sc.transform(X[:, idx]), y, sample_weight=w)
    return idx, sc, lr


def predict(model, X):
    idx, sc, lr = model
    return lr.predict_proba(sc.transform(X[:, idx]))[:, 1]


# ------------------------------------------------------------------ evaluation helpers
POST_GRIDS = {"compact": {"smooth_n": (1, 3), "min_on": (2, 3), "min_off": (2, 3)},
              "wide": {"smooth_n": (1, 3, 5), "min_on": (1, 2, 3), "min_off": (1, 2, 3, 5)}}


def post_key(r, select: str, max_fe: float):
    fe = r["false_episodes_per_hour_no_meal"]
    if select == "bacc":
        return (r["balanced_acc"], -fe if fe == fe else 0)
    return (fe <= max_fe, r["balanced_acc"] if fe <= max_fe else -fe)


def tune_post(rows, p, dec_thr, win_f, stride_f, hop_s, grid="compact", select="fe_cap", max_fe=1.0):
    """Search the streaming post-processing on out-of-fold window probabilities p. Returns (Post, report)."""
    g, best = POST_GRIDS[grid], None
    for on_thr in sorted({round(dec_thr, 2), round(min(dec_thr + 0.1, 0.95), 2)}):
        for gap, sn, mon, moff in itertools.product((0.1, 0.2), g["smooth_n"], g["min_on"], g["min_off"]):
            post = Post(sn, on_thr, max(on_thr - gap, 0.05), mon, moff)
            r = eval_post(rows, p, post, win_f, stride_f, hop_s)
            key = post_key(r, select, max_fe)
            if best is None or key > best[0]:
                best = (key, post, r)
    return best[1], best[2]


def eval_post(rows, p, post, win_f, stride_f, hop_s):
    tp = fp = tn = fn = 0
    fa, neg_h, det, cov = 0, 0.0, [], []
    per_sub = defaultdict(lambda: [0, 0])
    for r in rows:
        ev, on = run_post(p[r["a"]:r["b"]], post, win_f, stride_f, hop_s)
        n = len(on)
        if r["label"]:
            tp += on.sum(); fn += n - on.sum(); det.append(bool(on.any())); cov.append(on.mean())
        else:
            fp += on.sum(); tn += n - on.sum(); fa += sum(e[0] == "start" for e in ev); neg_h += n * stride_f * hop_s / 3600
        per_sub[(r["subtype"] or "-", r["label"])][0] += on.sum(); per_sub[(r["subtype"] or "-", r["label"])][1] += n
    rec, spec = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
    return {"balanced_acc": 0.5 * (rec + spec), "recall": rec, "specificity": spec,
            "false_episodes_per_hour_no_meal": fa / neg_h if neg_h else float("nan"),
            "meal_recordings_detected": float(np.mean(det)) if det else float("nan"),
            "meal_coverage": float(np.mean(cov)) if cov else float("nan"),
            "fraction_on_by_subtype": {f"{s}{'(meal)' if l else '(no_meal)'}": round(v[0] / max(v[1], 1), 3) for (s, l), v in per_sub.items()}}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--series_dir", required=True)
    ap.add_argument("--export_dir", required=True, help="deploy_config.json (class names + detection thresholds)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--k", type=int, default=10, help="number of features in the final model")
    ap.add_argument("--features_file", default=None, help="optional: force features, one 'kind::class' per line (skips selection)")
    ap.add_argument("--drop_single_class_groups", action="store_true",
                    help="train only on groups that contain both meal and no-meal recordings (single-class groups can teach shortcuts)")
    ap.add_argument("--allow_same_class", action="store_true", help="allow several features (frac/mean/events) of one class")
    ap.add_argument("--win_s", type=float, default=180.0)
    ap.add_argument("--stride_s", type=float, default=60.0)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--C", type=float, default=0.3, help="inverse L2 strength of the final logistic regression")
    ap.add_argument("--row_weight_power", type=float, default=0.5, help="window weight = n_windows_of_recording ** -power")
    ap.add_argument("--thresholds_json", default=None, help="optional {class name: threshold} overriding deploy_config.json")
    ap.add_argument("--post_grid", choices=sorted(POST_GRIDS), default="compact", help="post-processing search grid (see top of file)")
    ap.add_argument("--post_select", choices=["fe_cap", "bacc"], default="fe_cap", help="post-processing selection rule")
    ap.add_argument("--max_false_per_hour", type=float, default=1.0, help="cap used by --post_select fe_cap")
    a = ap.parse_args(argv)
    os.makedirs(a.out_dir, exist_ok=True)

    cfg = json.load(open(os.path.join(a.export_dir, "deploy_config.json")))
    meta = check_series(a.series_dir, cfg, a.export_dir)
    classes, hop_s = cfg["tag_classes"], cfg["hop_s"]
    thr = np.array(cfg["tag_thresholds_calibrated_on_2s_windows"], np.float32)
    if a.thresholds_json:
        ov = json.load(open(a.thresholds_json))
        thr = np.array([ov.get(c, t) for c, t in zip(classes, thr)], np.float32)
    win_f, stride_f = int(round(a.win_s / hop_s)), int(round(a.stride_s / hop_s))
    names = candidate_names(classes)

    X, y, grp, rows = load_windows(a, classes, thr, win_f, stride_f, hop_s)
    if a.drop_single_class_groups:
        labs = defaultdict(set)
        for r in rows:
            labs[r["group"]].add(r["label"])
        dropped = sorted(g for g, v in labs.items() if len(v) < 2)
        keep = [r for r in rows if len(labs[r["group"]]) == 2]
        idx = np.concatenate([np.arange(r["a"], r["b"]) for r in keep])
        X, y, grp = X[idx], y[idx], grp[idx]
        pos, new_rows = 0, []
        for r in keep:
            n = r["b"] - r["a"]; new_rows.append({**r, "a": pos, "b": pos + n}); pos += n
        rows = new_rows
        print(f"dropped single-class groups: {dropped}")
    w = np.concatenate([np.full(r["b"] - r["a"], (r["b"] - r["a"]) ** -a.row_weight_power) for r in rows])
    w = w / w.mean()
    n_groups = len(set(grp))
    print(f"{len(rows)} labelled recordings/segments, {len(X)} windows ({a.win_s:.0f} s every {a.stride_s:.0f} s), "
          f"{n_groups} groups; meal windows {int(y.sum())}, no-meal windows {int((1 - y).sum())}")
    assert len({g for g, l in zip(grp, y) if l}) >= 2 and len({g for g, l in zip(grp, y) if not l}) >= 2, \
        "need at least 2 groups of each class for cross-validation"
    forced = None
    if a.features_file:
        wanted = [l.split("#", 1)[0].strip() for l in open(a.features_file)]
        wanted = [l for l in wanted if l]
        unknown = [l for l in wanted if l not in names]
        assert not unknown, f"--features_file: unknown features {unknown} (format kind::class, kinds frac|mean|events)"
        print("forced features:", wanted)
        forced = [names.index(l) for l in wanted]

    # ---- grouped cross-validation with selection inside the folds
    folds = min(a.folds, n_groups)
    oof = np.full(len(y), np.nan)
    sel_count = defaultdict(int)
    for tr, te in GroupKFold(folds).split(X, y, grp):
        if len(set(y[tr])) < 2:
            print("[warn] a fold had one class only in training; skipped"); continue
        m = fit(X[tr], y[tr], w[tr], a.k, a.C, forced, names, not a.allow_same_class)
        oof[te] = predict(m, X[te])
        for j in m[0]:
            sel_count[names[j]] += 1
    ok = ~np.isnan(oof)
    auc, ap_ = roc_auc_score(y[ok], oof[ok]), average_precision_score(y[ok], oof[ok])
    pr, rc, th = precision_recall_curve(y[ok], oof[ok])
    f1 = 2 * pr * rc / np.maximum(pr + rc, 1e-9)
    dec_thr = float(th[int(np.argmax(f1[:-1]))])
    print(f"out-of-fold window level: AUC {auc:.3f}, AP {ap_:.3f}, best-F1 threshold {dec_thr:.2f} (F1 {f1[:-1].max():.3f})")

    # ---- tune the streaming post-processing on the out-of-fold probabilities
    post, rep = tune_post(rows, np.nan_to_num(oof, nan=0.0), dec_thr, win_f, stride_f, hop_s,
                          a.post_grid, a.post_select, a.max_false_per_hour)
    print(f"streaming post-processing {post}")
    print("  " + json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rep.items() if k != 'fraction_on_by_subtype'}))
    print("  fraction of windows ON by subtype:", rep["fraction_on_by_subtype"])

    # ---- final model on everything
    idx, sc, lr = fit(X, y, w, a.k, a.C, forced, names, not a.allow_same_class)
    feats = []
    for j, mu, sd, c in zip(idx, sc.mean_, sc.scale_, lr.coef_[0]):
        kind, cls = parse_feat(names[j])
        feats.append({"kind": kind, "class": cls, "mu": float(mu), "sd": float(sd), "coef": float(c)})
    model = {"version": 1, "frame_hop_s": hop_s, "window_s": a.win_s, "stride_s": a.stride_s, "features": feats,
             "intercept": float(lr.intercept_[0]), "post": {"smooth_n": post.smooth_n, "on_thr": post.on_thr, "off_thr": post.off_thr,
                                                            "min_on": post.min_on, "min_off": post.min_off},
             "thresholds": {f["class"]: float(thr[classes.index(f["class"])]) for f in feats},
             "tag_model_sha256": meta.get("tag_model_sha256"), "tag_precision": meta.get("precision")}
    post_search = {"grid": a.post_grid, "select": a.post_select, "max_false_per_hour": a.max_false_per_hour}
    json.dump(model, open(os.path.join(a.out_dir, "meal_model.json"), "w"), indent=1)
    report = {"n_recordings": len(rows), "n_windows": int(len(X)), "n_groups": n_groups, "oof_auc": auc, "oof_ap": ap_,
              "decision_threshold": dec_thr, "post": model["post"], "post_search": post_search, "streaming_oof": rep,
              "selected_features": [{"name": f"{f['kind']}::{f['class']}", "coef": f["coef"]} for f in feats],
              "selection_stability_folds": dict(sorted(sel_count.items(), key=lambda kv: -kv[1])[:20]), "n_folds": folds}
    json.dump(report, open(os.path.join(a.out_dir, "report.json"), "w"), indent=1)
    with open(os.path.join(a.out_dir, "oof_windows.csv"), "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["audio_path", "window", "label", "oof_prob"])
        for r in rows:
            for i in range(r["a"], r["b"]):
                wr.writerow([r["path"], i - r["a"], r["label"], f"{oof[i]:.4f}"])
    print("selected features (standardised coefficients):")
    for f in sorted(feats, key=lambda f: -abs(f["coef"])):
        print(f"  {f['coef']:+.2f}  {f['kind']}::{f['class']}   (chosen in {sel_count.get(f['kind'] + '::' + f['class'], 0)}/{folds} folds)")
    print(f"-> {os.path.join(a.out_dir, 'meal_model.json')}  (copy to the app's src/main/assets/)")


if __name__ == "__main__":
    main()
