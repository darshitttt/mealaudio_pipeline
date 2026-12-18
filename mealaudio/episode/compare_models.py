"""Compare feature sets and classifier types for the meal / no-meal episode classifier with LEAVE-ONE-GROUP-OUT validation.

  python -m mealaudio.episode.compare_models --labels labels/labels_matched.csv --series_dir data/episodes/series_mn10 \
      --export_dir exports/tags_mn10 --out_dir runs/episode_cmp_mn10 --classes_file configs/episode/features_mean10.txt \
      --models logreg,gbt,rf,cnn1d

--classes_file: one class per line; 'kind::class' lines (a train_episode --features_file) are accepted too, the kind is ignored.

Why this report: pooled AUC is inflated by groups that contain one class only (they let a model separate recording conditions).
The honest numbers are the AUC INSIDE every held-out group that has both classes (mean and minimum), plus recall / specificity on
the single-class groups. Models: logreg (extended summaries), gbt (shallow gradient boosting), rf (extra trees), cnn1d (small 1D-CNN on the
raw per-class probability series with channel dropout). Nothing is tuned on the held-out group; the grids are small on purpose, so the
ranking still carries some selection optimism with only a handful of groups.
"""
import argparse
import csv
import json
import os
import pickle
import warnings

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from . import features_v2 as fv
from .series import check_series
from .stream import Post
from .train_episode import eval_post

warnings.filterwarnings("ignore")


def balance(y, w):
    cw = {c: len(y) / (2.0 * max((y == c).sum(), 1)) for c in (0, 1)}
    return w * np.array([cw[int(v)] for v in y])


class LogReg:
    def __init__(self, C): self.C = C
    def fit(self, X, y, w):
        self.sc = StandardScaler().fit(X)
        self.m = LogisticRegression(C=self.C, class_weight="balanced", max_iter=3000).fit(self.sc.transform(X), y, sample_weight=w); return self
    def predict(self, X): return self.m.predict_proba(self.sc.transform(X))[:, 1]


class Gbt:
    def __init__(self, depth): self.depth = depth
    def fit(self, X, y, w):
        self.m = GradientBoostingClassifier(n_estimators=120, learning_rate=0.05, max_depth=self.depth, subsample=0.8,
                                            min_samples_leaf=20, random_state=0).fit(X, y, sample_weight=balance(y, w)); return self
    def predict(self, X): return self.m.predict_proba(X)[:, 1]


class Et:
    def fit(self, X, y, w):
        self.m = ExtraTreesClassifier(n_estimators=300, min_samples_leaf=10, max_features="sqrt", class_weight="balanced_subsample",
                                      n_jobs=-1, random_state=0).fit(X, y, sample_weight=w); return self
    def predict(self, X): return self.m.predict_proba(X)[:, 1]


class Cnn1d:
    """Small 1D-CNN on (K classes, steps); channel dropout + noise + time shift against shortcut learning. Needs torch."""
    def __init__(self, hidden=16, epochs=40, seeds=3, ch_drop=0.15):
        self.h, self.epochs, self.seeds, self.cd = hidden, epochs, seeds, ch_drop

    def _net(self, K):
        import torch.nn as nn
        h = self.h
        class Net(nn.Module):
            def __init__(s):
                super().__init__()
                s.c1, s.c2, s.dr, s.fc = nn.Conv1d(K, h, 5, padding=2), nn.Conv1d(h, h, 5, padding=2), nn.Dropout(0.3), nn.Linear(2 * h, 1)
            def forward(s, x):
                import torch, torch.nn.functional as F
                x = s.dr(F.relu(s.c1(x))); x = F.relu(s.c2(x))
                return s.fc(s.dr(torch.cat([x.mean(-1), x.amax(-1)], 1))).squeeze(-1)
        return Net()

    def fit(self, X, y, w):
        import torch, torch.nn.functional as F
        self.mu, self.sd = X.mean((0, 2), keepdims=True), X.std((0, 2), keepdims=True) + 1e-6
        Xt, yt, wt = torch.tensor((X - self.mu) / self.sd, dtype=torch.float32), torch.tensor(y, dtype=torch.float32), torch.tensor(balance(y, w), dtype=torch.float32)
        self.nets = []
        for s in range(self.seeds):
            torch.manual_seed(s); net = self._net(X.shape[1]); opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
            for ep in range(self.epochs):
                net.train(); perm = torch.randperm(len(Xt))
                for i in range(0, len(Xt), 64):
                    b = perm[i:i + 64]; xb = Xt[b]
                    xb = xb * (torch.rand(len(b), xb.shape[1], 1) > self.cd).float() + 0.1 * torch.randn_like(xb)      # channel dropout + noise
                    xb = torch.roll(xb, int(torch.randint(-3, 4, (1,))), dims=2)                                      # small time shift
                    loss = (F.binary_cross_entropy_with_logits(net(xb), yt[b], reduction="none") * wt[b]).mean()
                    opt.zero_grad(); loss.backward(); opt.step()
            self.nets.append(net.eval())
        return self

    def predict(self, X):
        import torch
        with torch.no_grad():
            Xt = torch.tensor((X - self.mu) / self.sd, dtype=torch.float32)
            return np.mean([torch.sigmoid(n(Xt)).numpy() for n in self.nets], axis=0)


def configs(models, have_torch):
    out = []
    for m in models:
        if m == "logreg":
            out += [(f"logreg_ext_C{c}", "ext", (lambda c=c: LogReg(c))) for c in (0.03, 0.1, 0.3)]
        elif m == "gbt":
            out += [(f"gbt_ext_d{d}", "ext", (lambda d=d: Gbt(d))) for d in (2, 3)]
        elif m == "rf":
            out += [("extratrees_ext", "ext", Et)]
        elif m == "cnn1d":
            if have_torch:
                out += [("cnn1d_raw_h16", "raw", lambda: Cnn1d(16)), ("cnn1d_raw_h32", "raw", lambda: Cnn1d(32))]
            else:
                print("[skip] cnn1d needs torch")
    return out


def logo_splits(groups, single_groups, drop_single):
    ug = sorted(set(groups))
    folds = ([(g,) for g in ug] if len(ug) <= 12 else [tuple(sorted(set(groups[te]))) for _, te in GroupKFold(10).split(groups, groups=groups)])
    for held in folds:
        te = np.where(np.isin(groups, held))[0]
        tr = np.where(~np.isin(groups, held) & ~(np.isin(groups, list(single_groups)) if drop_single else False))[0]
        yield tr, te


def read_class_list(path):
    """Class names, one per line; 'kind::class' lines are reduced to the class (order kept, duplicates removed)."""
    out = []
    for l in open(path):
        l = l.split("#", 1)[0].strip()
        if not l:
            continue
        c = l.split("::", 1)[1] if "::" in l else l
        if c not in out:
            out.append(c)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True); ap.add_argument("--series_dir", required=True); ap.add_argument("--export_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--classes_file", default=None, help="class names to use, one per line (default: all). 7-10 relevant classes recommended")
    ap.add_argument("--models", default="logreg,gbt,rf,cnn1d")
    ap.add_argument("--win_s", type=float, default=180.0); ap.add_argument("--stride_s", type=float, default=60.0)
    ap.add_argument("--steps", type=int, default=36, help="time steps of the raw series (180 s / 36 = 5 s)")
    ap.add_argument("--single_class_groups", choices=["train", "drop"], default="train",
                    help="'drop': never train on groups that contain one class only (tests whether they teach shortcuts)")
    ap.add_argument("--row_weight_power", type=float, default=0.5)
    a = ap.parse_args(argv)
    os.makedirs(a.out_dir, exist_ok=True)
    try:
        import torch  # noqa
        have_torch = True
    except ImportError:
        have_torch = False

    cfg = json.load(open(os.path.join(a.export_dir, "deploy_config.json")))
    check_series(a.series_dir, cfg, a.export_dir)
    classes, hop = cfg["tag_classes"], cfg["hop_s"]
    thr = np.array(cfg["tag_thresholds_calibrated_on_2s_windows"], np.float32)
    names = read_class_list(a.classes_file) if a.classes_file else classes
    missing = [n for n in names if n not in classes]
    assert not missing, f"--classes_file: classes not in the tag model: {missing}"
    sel = [classes.index(n) for n in names]
    win_f, stride_f = int(round(a.win_s / hop)), int(round(a.stride_s / hop))
    Xe, Xr, y, grp, rows = fv.build(a.labels, a.series_dir, sel, thr, win_f, stride_f, hop, a.steps)
    grp = np.array([str(g) for g in grp], dtype=object)
    w = np.concatenate([np.full(r["b"] - r["a"], (r["b"] - r["a"]) ** -a.row_weight_power) for r in rows]); w /= w.mean()
    ug = sorted(set(grp))
    mixed = [g for g in ug if len(set(y[grp == g])) == 2]
    single = [g for g in ug if g not in mixed]
    print(f"{len(rows)} recordings, {len(y)} windows, {len(names)} classes, groups with both classes: {mixed}; single-class groups: "
          f"{[(g, 'meal' if y[grp == g][0] else 'no_meal') for g in single]}")
    data = {"ext": Xe, "raw": Xr}

    results, oofs = [], {}
    post = Post(3, 0.5, 0.3, 2, 3)
    for name, fs, make in configs([m.strip() for m in a.models.split(",")], have_torch):
        oof = np.full(len(y), np.nan)
        for tr, te in logo_splits(grp, single, a.single_class_groups == "drop"):
            if len(set(y[tr])) < 2:
                continue
            oof[te] = make().fit(data[fs][tr], y[tr], w[tr]).predict(data[fs][te])
        ok = ~np.isnan(oof)
        within = {g: float(roc_auc_score(y[grp == g], oof[grp == g])) for g in mixed if ok[grp == g].all()}
        sc = {g: float(((oof[grp == g] >= 0.5) == bool(y[grp == g][0])).mean()) for g in single if ok[grp == g].all()}
        sim = eval_post(rows, np.nan_to_num(oof, nan=0.0), post, win_f, stride_f, hop)
        r = {"config": name, "pooled_auc": float(roc_auc_score(y[ok], oof[ok])), "pooled_ap": float(average_precision_score(y[ok], oof[ok])),
             "mean_within_auc": float(np.mean(list(within.values()))) if within else float("nan"),
             "min_within_auc": float(np.min(list(within.values()))) if within else float("nan"), "within_auc": within,
             "single_class_correct_at_0.5": sc, "false_episodes_per_hour": sim["false_episodes_per_hour_no_meal"],
             "meal_recordings_detected": sim["meal_recordings_detected"]}
        results.append(r); oofs[name] = oof
        print(f"{name:18s} pooledAUC {r['pooled_auc']:.3f}  within-group AUC mean {r['mean_within_auc']:.3f} min {r['min_within_auc']:.3f}  "
              f"{ {g: round(v, 2) for g, v in within.items()} }  single-class acc {({g: round(v, 2) for g, v in sc.items()})}  "
              f"FP/h {r['false_episodes_per_hour']:.2f}  meals detected {r['meal_recordings_detected']:.2f}")
    results.sort(key=lambda r: -np.nan_to_num(r["mean_within_auc"], nan=-1))
    json.dump({"classes": names, "single_class_groups": a.single_class_groups, "results": results}, open(os.path.join(a.out_dir, "results.json"), "w"), indent=1)
    print("\nranking by mean within-group AUC:")
    for r in results:
        print(f"  {r['config']:18s} {r['mean_within_auc']:.3f} (min {r['min_within_auc']:.3f}, pooled {r['pooled_auc']:.3f})")
    best = results[0]["config"]
    with open(os.path.join(a.out_dir, f"oof_{best}.csv"), "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["audio_path", "window", "label", "group", "oof_prob"])
        for r in rows:
            for i in range(r["a"], r["b"]):
                wr.writerow([r["path"], i - r["a"], r["label"], r["group"], f"{oofs[best][i]:.4f}"])
    # final fit of the winner on all windows (sklearn models are pickled; the CNN state is saved with torch)
    name, fs, make = next(c for c in configs([m.strip() for m in a.models.split(",")], have_torch) if c[0] == best)
    final = make().fit(data[fs], y, w)
    if isinstance(final, Cnn1d):
        import torch
        torch.save({"nets": [n.state_dict() for n in final.nets], "mu": final.mu, "sd": final.sd, "classes": names, "steps": a.steps, "hidden": final.h},
                   os.path.join(a.out_dir, f"final_{best}.pt"))
    else:
        pickle.dump({"model": final, "classes": names, "features": fv.ext_names(names)}, open(os.path.join(a.out_dir, f"final_{best}.pkl"), "wb"))
    print(f"winner '{best}' fitted on all windows -> {a.out_dir}  (Android export of the winner is the next step; it is not done here)")


if __name__ == "__main__":
    main()
