"""Synthetic check of compare_models.py (torch optional for cnn1d). Verifies wiring and that within-group AUC is high on easy synthetic data.
   python scripts/compare_models_smoke_test.py [--keep]"""
import argparse, csv, json, os, shutil, subprocess, sys, tempfile
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts"))
import episode_smoke_test as base          # reuses the synthetic tag-series generator (CLASSES, synth, rng)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--keep", action="store_true"); a = ap.parse_args()
    tmp = tempfile.mkdtemp(prefix="compare_models_"); print("workdir", tmp)
    exp, sd = os.path.join(tmp, "export"), os.path.join(tmp, "series"); os.makedirs(exp); os.makedirs(sd)
    K, C = len(base.CLASSES), base.CLASSES
    json.dump({"mode": "tags_only", "sample_rate": 32000, "window_s": 3.0, "hop_s": 1.0, "tag_classes": C, "tag_groups": [""] * K,
               "speech_index": 8, "tag_thresholds_calibrated_on_2s_windows": [0.5] * K}, open(os.path.join(exp, "deploy_config.json"), "w"))
    json.dump({"classes": C, "frame_hop_s": 1.0, "window_s": 3.0, "precision": "fp32", "tag_model_sha256": "synthetic"}, open(os.path.join(sd, "series_meta.json"), "w"))
    rows, lab = [], []
    def add(name, kind, group, n, shift=0.0):
        S = base.synth(kind, n)
        if shift:
            S = np.clip(S + shift, 0, 1).astype("f4")           # recording-condition offset of a single-class group (a shortcut)
        p = os.path.join(sd, f"{name}.npy"); np.save(p, S); rows.append({"audio_path": p, "npy": p, "n_frames": n})
        lab.append([p, "meal" if kind == "meal" else "no_meal", "", "", group, kind])
    for h in range(5):
        for k, kind in enumerate(("meal", "cooking", "dishwasher", "tv")):
            add(f"h{h}_{k}", kind, f"house{h}", int(base.rng.integers(1500, 2400)))
    for k in range(4): add(f"mealonly{k}", "meal", "mealOnly", 2000, shift=0.05)
    for k in range(4): add(f"noonly{k}", "cooking", "noMealOnly", 2000, shift=-0.0)
    with open(os.path.join(sd, "index.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["audio_path", "npy", "n_frames"]); w.writeheader(); w.writerows(rows)
    with open(os.path.join(tmp, "labels.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["audio_path", "label", "start_s", "end_s", "group", "subtype"]); w.writerows(lab)
    open(os.path.join(tmp, "classes10.txt"), "w").write("\n".join(["Chewing, mastication", "Cutlery, silverware", "Chink, clink", "Dishes, pots, and pans", "Glass",
                                                                    "Pour", "Speech", "Walk, footsteps", "Door", "Cupboard open or close"]))
    for mode in ("train", "drop"):
        out = os.path.join(tmp, f"cmp_{mode}")
        print(f"\n$ compare_models --single_class_groups {mode}")
        subprocess.run([sys.executable, "-m", "mealaudio.episode.compare_models", "--labels", os.path.join(tmp, "labels.csv"), "--series_dir", sd,
                        "--export_dir", exp, "--out_dir", out, "--classes_file", os.path.join(tmp, "classes10.txt"), "--single_class_groups", mode],
                       check=True, cwd=ROOT)
        res = json.load(open(os.path.join(out, "results.json")))["results"]
        assert res and res[0]["mean_within_auc"] > 0.85, res[0]
    print("\nEPISODE V2 SMOKE TEST PASSED"); 
    if a.keep: print("kept", tmp)
    else: shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
