"""Synthetic end-to-end check of the episode pipeline (torch-free, ~1 min):
   wav -> series (tiny stand-in ONNX model) -> features -> grouped CV -> meal_model.json -> streaming reference.
   Verifies wiring, NOT model quality.      python scripts/episode_smoke_test.py [--keep]"""
import argparse, csv, json, os, shutil, subprocess, sys, tempfile
import numpy as np, soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
CLASSES = ["Cutlery, silverware", "Dishes, pots, and pans", "Chewing, mastication", "Pour", "Glass", "Water tap, faucet",
           "Frying (food)", "Microwave oven", "Speech", "Music", "Television", "Silence", "Clatter", "Chink, clink", "Door",
           "Cupboard open or close", "Walk, footsteps", "Typing", "Keys jangling", "Breathing", "Telephone", "Dog"]
K = len(CLASSES); ix = {c: i for i, c in enumerate(CLASSES)}
rng = np.random.default_rng(0)


def run(*args):
    print("\n$", " ".join(args)); subprocess.run([sys.executable, "-m", *args], check=True, cwd=ROOT)


def events(n, rate_per_min, width=(3, 6), hi=(0.6, 0.95)):
    p = np.zeros(n)
    for _ in range(rng.poisson(rate_per_min * n / 60.0)):
        s = rng.integers(0, n); w = rng.integers(*width); p[s:s + w] = rng.uniform(*hi)
    return p


def synth(kind, n):
    S = rng.uniform(0.0, 0.06, (n, K))
    def put(c, rate, **kw): S[:, ix[c]] = np.maximum(S[:, ix[c]], events(n, rate, **kw))
    def level(c, lo, hi): S[:, ix[c]] = np.maximum(S[:, ix[c]], rng.uniform(lo, hi, n))
    if kind == "meal":
        put("Chewing, mastication", 5); put("Cutlery, silverware", 3); put("Dishes, pots, and pans", 0.6); put("Glass", 0.8)
        put("Speech", 2, width=(8, 25)); put("Pour", 0.3)
        if rng.random() < 0.4: level("Television", 0.2, 0.7)
    elif kind == "cooking":
        level("Frying (food)", 0.3, 0.9); put("Microwave oven", 0.3); put("Water tap, faucet", 1.0); put("Dishes, pots, and pans", 1.5)
        put("Speech", 1, width=(8, 25))
    elif kind == "dishwasher":
        put("Dishes, pots, and pans", 8); put("Clatter", 6); put("Cupboard open or close", 3); put("Water tap, faucet", 0.8)
        put("Cutlery, silverware", 3)
    elif kind == "tv":
        level("Television", 0.4, 0.9); put("Speech", 3, width=(8, 25)); put("Music", 1)
    else:
        level("Silence", 0.3, 0.9)
    return S.astype("f4")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--keep", action="store_true"); a = ap.parse_args()
    tmp = tempfile.mkdtemp(prefix="episode_smoke_"); print("workdir", tmp)
    exp = os.path.join(tmp, "export"); os.makedirs(exp)
    # --- stand-in export dir: tiny ONNX graph (mel -> mean -> linear -> sigmoid) + synthetic mel constants
    import onnx
    from onnx import TensorProto as T, helper as h, numpy_helper as nh
    W = nh.from_array(rng.normal(0, 1, (1, K)).astype("f4"), "W"); B = nh.from_array(rng.normal(0, 1, (K,)).astype("f4"), "B")
    g = h.make_graph([h.make_node("ReduceMean", ["mel"], ["m"], keepdims=0, axes=[1, 2, 3]),
                      h.make_node("Reshape", ["m", "shape"], ["m2"]), h.make_node("MatMul", ["m2", "W"], ["z"]),
                      h.make_node("Add", ["z", "B"], ["zz"]), h.make_node("Sigmoid", ["zz"], ["tag_probs"])], "tags",
                     [h.make_tensor_value_info("mel", T.FLOAT, [1, 1, 128, 300])], [h.make_tensor_value_info("tag_probs", T.FLOAT, [1, K])],
                     [W, B, nh.from_array(np.array([1, 1], dtype=np.int64), "shape")])
    mdl = h.make_model(g, opset_imports=[h.make_opsetid("", 13)]); mdl.ir_version = 9
    onnx.save(mdl, os.path.join(exp, "tags_fp32.onnx"))
    basis = np.zeros((128, 513), "f4")
    for m in range(128): basis[m, m * 4: m * 4 + 8] = 1.0 / 8
    win = np.zeros(1024, "f4"); win[112:912] = np.hanning(800)
    np.savez(os.path.join(exp, "mel_constants.npz"), mel_basis=basis, window=win, sr=np.array(32000), hop=np.array(320), preemph=np.array(0.97, "f4"))
    json.dump({"mode": "tags_only", "sample_rate": 32000, "window_s": 3.0, "hop_s": 1.0, "mel_frames": 300, "tag_classes": CLASSES,
               "tag_groups": [""] * K, "speech_index": ix["Speech"], "tag_thresholds_calibrated_on_2s_windows": [0.5] * K},
              open(os.path.join(exp, "deploy_config.json"), "w"))
    # --- 1) extract_series on three short wavs (plumbing, incl. resampling from 16 kHz)
    wd = os.path.join(tmp, "wav"); os.makedirs(wd)
    with open(os.path.join(tmp, "wav_labels.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["audio_path", "label", "start_s", "end_s", "group", "subtype"])
        for i, sr in enumerate((16000, 32000, 44100)):
            p = os.path.join(wd, f"w{i}.wav"); sf.write(p, 0.05 * rng.standard_normal(sr * 20).astype("f4"), sr)
            w.writerow([p, "meal" if i == 0 else "no_meal", "", "", f"h{i}", "x"])
    run("mealaudio.episode.extract_series", "--labels", os.path.join(tmp, "wav_labels.csv"), "--export_dir", exp,
        "--out_dir", os.path.join(tmp, "wav_series"), "--workers", "2")
    idx = list(csv.DictReader(open(os.path.join(tmp, "wav_series", "index.csv"))))
    assert len(idx) == 3 and all(np.load(r["npy"]).shape == (18, K) for r in idx), "extract_series shape check failed"
    # --- 2) synthetic series for the classifier (8 households x 5 activity types, 25-45 min each)
    sd = os.path.join(tmp, "series"); os.makedirs(sd); rows, lab = [], []
    for hh in range(8):
        for kind in ("meal", "meal", "cooking", "dishwasher", "tv", "quiet"):
            n = int(rng.integers(1500, 2700)); S = synth(kind, n)
            p = os.path.join(sd, f"h{hh}_{kind}_{len(rows)}.npy"); np.save(p, S)
            rows.append({"audio_path": p, "npy": p, "n_frames": n})
            lab.append([p, "meal" if kind == "meal" else "no_meal", "", "", f"household{hh}", kind])
    with open(os.path.join(sd, "index.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["audio_path", "npy", "n_frames"]); w.writeheader(); w.writerows(rows)
    json.dump({"classes": CLASSES, "frame_hop_s": 1.0, "window_s": 3.0, "precision": "fp32", "tag_model_sha256": "synthetic"}, open(os.path.join(sd, "series_meta.json"), "w"))
    with open(os.path.join(tmp, "labels.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["audio_path", "label", "start_s", "end_s", "group", "subtype"]); w.writerows(lab)
    out = os.path.join(tmp, "run")
    run("mealaudio.episode.train_episode", "--labels", os.path.join(tmp, "labels.csv"), "--series_dir", sd, "--export_dir", exp, "--out_dir", out, "--k", "8")
    rep = json.load(open(os.path.join(out, "report.json")))
    assert rep["oof_auc"] > 0.9, rep["oof_auc"]
    # --- 3) streaming reference on a meal followed by a dishwasher recording
    from mealaudio.episode.stream import run_model
    model = json.load(open(os.path.join(out, "meal_model.json")))
    seq = np.vstack([synth("quiet", 900), synth("meal", 2400), synth("dishwasher", 1500), synth("quiet", 600)])
    pr, (ev, on) = run_model(seq, model, CLASSES)
    print("\nstreaming events (s):", [(t, round(x)) for t, x in ev], " (meal is frames 900-3300)")
    print(f"SMOKE TEST PASSED (oof AUC {rep['oof_auc']:.3f})")
    if a.keep: print("kept", tmp)
    else: shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
