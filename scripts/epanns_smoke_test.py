"""Synthetic end-to-end check of the E-PANNs scripts (random weights, ~3-5 min on CPU): load -> export -> int8 -> eval -> series.
Verifies wiring and that the front end survives export/quantisation, NOT accuracy.   python scripts/epanns_smoke_test.py [--keep]"""
import argparse, csv, json, os, shutil, subprocess, sys, tempfile
import numpy as np, soundfile as sf, torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from mealaudio.epanns.model import Cnn14Pruned, load_model
from mealaudio.tags.ontology import AudioSetOntology, Taxonomy


def run(*args):
    print("\n$", " ".join(args)); subprocess.run([sys.executable, "-m", *args], check=True, cwd=ROOT)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--keep", action="store_true"); a = ap.parse_args()
    tmp = tempfile.mkdtemp(prefix="epanns_smoke_"); rng = np.random.default_rng(0); print("workdir", tmp)
    torch.manual_seed(0)
    ck = os.path.join(tmp, "epanns_random.pth"); torch.save({"model": Cnn14Pruned().state_dict()}, ck)
    load_model("builtin", ck)                                  # prints missing/unexpected keys: both must be empty
    # --impl repo path: a fake 'repo' module exposing the class under the name the real repo uses
    os.makedirs(os.path.join(tmp, "fake_repo")); open(os.path.join(tmp, "fake_repo", "fake_epanns.py"), "w").write(
        "from mealaudio.epanns.model import Cnn14Pruned\nclass Cnn14_pruned(Cnn14Pruned):\n    pass\n")
    load_model("repo", ck, repo_dir=os.path.join(tmp, "fake_repo"), model_import="fake_epanns:Cnn14_pruned")
    classes = os.path.join(ROOT, "configs", "classes", "meal22.txt")
    tax = Taxonomy.from_file(classes, AudioSetOntology()); K = len(tax)
    exp = os.path.join(tmp, "export")
    run("mealaudio.epanns.export_onnx", "--ckpt", ck, "--classes", classes, "--out_dir", exp, "--dynamic_batch")
    wd = os.path.join(tmp, "wav"); os.makedirs(wd); man = os.path.join(tmp, "man"); os.makedirs(man)
    recs, paths = [], []
    for i in range(8):
        sr_i = 16000 if i % 2 else 44100
        p = os.path.join(wd, f"c{i}.wav"); x = 0.05 * rng.standard_normal(sr_i * 12).astype("f4"); x[::4000] += 0.5
        sf.write(p, x, sr_i); paths.append(p)
        recs.append({"path": p, "start": 0.0, "dur": None, "labels": [i % K, (i + 3) % K], "events": [], "source": "smoke", "split": "val"})
    for s in ("val", "eval"):
        with open(os.path.join(man, f"{s}.jsonl"), "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in recs)
    json.dump([{"name": n} for n in tax.names], open(os.path.join(man, "classes.json"), "w"))
    open(os.path.join(tmp, "calib.txt"), "w").write("\n".join(paths))
    run("mealaudio.epanns.quantize_onnx", "--export_dir", exp, "--calib_list", os.path.join(tmp, "calib.txt"), "--n_calib", "12", "--n_check", "6")
    run("mealaudio.export.eval_onnx", "--export_dir", exp, "--precision", "both", "--manifest", os.path.join(man, "val.jsonl"), "--calibrate")
    lab = os.path.join(tmp, "labels.csv")
    with open(lab, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["audio_path", "label", "start_s", "end_s", "group", "subtype"])
        for i, p in enumerate(paths[:2]): w.writerow([p, "meal" if i == 0 else "no_meal", "", "", f"g{i}", ""])
    for prec in ("fp32", "int8"):
        run("mealaudio.episode.extract_series", "--labels", lab, "--export_dir", exp, "--precision", prec, "--out_dir", os.path.join(tmp, f"series_{prec}"), "--workers", "2")
    idx = list(csv.DictReader(open(os.path.join(tmp, "series_fp32", "index.csv"))))
    S = np.load(idx[0]["npy"]); print("series shape", S.shape)
    assert S.shape == (10, K), S.shape   # 12 s file, 3 s windows every 1 s -> 10 frames
    # optional: head fine-tuning (needs torchaudio for the shared augmentation code)
    try:
        import torchaudio  # noqa
        for sp in ("train",):
            with open(os.path.join(man, f"{sp}.jsonl"), "w") as f:
                f.writelines(json.dumps({**r, "split": sp}) + "\n" for r in recs)
        hd = os.path.join(tmp, "head")
        run("mealaudio.epanns.train_head", "--ckpt", ck, "--classes", classes, "--manifest_dir", man, "--out_dir", hd, "--epochs", "1",
            "--batch_size", "4", "--workers", "0", "--clip_s", "4")
        run("mealaudio.epanns.export_onnx", "--ckpt", ck, "--classes", classes, "--out_dir", os.path.join(tmp, "export_head"), "--head_ckpt", os.path.join(hd, "head.pt"))
    except ImportError:
        print("torchaudio not installed: skipped the train_head test")
    print("\nEPANNS SMOKE TEST PASSED")
    if a.keep: print("kept", tmp)
    else: shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
