"""Synthetic check of the EfficientAT tags-only path THROUGH THE PIPELINE RUNNER (CPU, ~2-4 min; downloads mn10_as once):
   checkpoint (pretrained head rows, no training) -> export -> quantize -> eval_tags -> series   (python -m mealaudio run ...)
Verifies wiring, the torch-vs-NumPy mel parity and that extract_series reproduces the graph on full recordings, NOT accuracy.

   python scripts/tags_pipeline_smoke_test.py [--keep] [--backbone mn10_as]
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
import torch
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from mealaudio.common.backbone import Backbone  # noqa: E402
from mealaudio.tags.model import TagModel  # noqa: E402
from mealaudio.tags.ontology import Taxonomy  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--backbone", default="mn10_as")
    a = ap.parse_args()
    tmp = tempfile.mkdtemp(prefix="tags_pipeline_smoke_")
    print("workdir", tmp)
    rng = np.random.default_rng(0)
    classes = os.path.join(ROOT, "configs", "classes", "meal22.txt")
    tax = Taxonomy.from_file(classes)
    K = len(tax)

    # 1) a checkpoint in the exact format of mealaudio.tags.train (head = pretrained AudioSet rows, no training)
    bb = Backbone(a.backbone)
    m = TagModel(bb, K, rows_527=[c.idx527 for c in tax.classes]).eval()
    ck = os.path.join(tmp, "runs", "tags", "best.pt")
    os.makedirs(os.path.dirname(ck))
    torch.save({"head": m.head.state_dict(), "backbone": a.backbone, "sr": 32000, "n_mels": 128, "hidden": 1280,
                "classes": [vars(c) for c in tax.classes], "thresholds": [0.3] * K, "cfg": {}}, ck)

    # 2) a few wav files (different sample rates) + manifests + episode labels
    wd = os.path.join(tmp, "wav")
    os.makedirs(wd)
    recs, labs = [], []
    for i in range(6):
        sr = (16000, 32000, 44100)[i % 3]
        x = 0.05 * rng.standard_normal(sr * 25).astype("f4")
        x[:: sr // 3] += 0.6                                        # clicks, so the probabilities are not all alike
        p = os.path.join(wd, f"w{i}.wav")
        sf.write(p, x, sr)
        recs.append({"path": p, "start": 0.0, "dur": None, "labels": [i % K, (i + 7) % K], "events": [], "source": "smoke", "split": "eval"})
        labs.append([p, "meal" if i % 2 else "no_meal", "", "", f"g{i // 2}", ""])
    man = os.path.join(tmp, "manifests")
    os.makedirs(man)
    with open(os.path.join(man, "eval.jsonl"), "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in recs)
    with open(os.path.join(man, "noise_files.txt"), "w") as f:
        f.write("\n".join(r["path"] for r in recs))
    with open(os.path.join(tmp, "labels.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["audio_path", "label", "start_s", "end_s", "group", "subtype"])
        w.writerows(labs)

    # 3) pipeline config (absolute paths) and the runner
    exp, sd = os.path.join(tmp, "exports", "tags"), os.path.join(tmp, "series")
    cfg = {"name": "smoke_tags", "classes": classes,
           "model": {"kind": "efficientat", "train_config": os.path.join(ROOT, "configs", "tags", "mn10.yaml"), "checkpoint": ck},
           "manifests": {"dir": man}, "export": {"dir": exp, "win_s": 3.0, "hop_s": 1.0},
           "quantize": {"calib_list": os.path.join(man, "noise_files.txt"), "n_calib": 16},
           "eval_tags": {"manifest": os.path.join(man, "eval.jsonl"), "precision": "both", "hop_s": 1.5},
           "episode": {"labels": os.path.join(tmp, "labels.csv"), "precision": "fp32", "series_dir": sd, "workers": 2}}
    cp = os.path.join(tmp, "pipeline.yaml")
    yaml.safe_dump(cfg, open(cp, "w"), sort_keys=False)
    run = lambda *s: subprocess.run([sys.executable, "-m", "mealaudio", *s], check=True, cwd=ROOT)
    run("run", "--config", cp, "export", "quantize", "eval_tags", "series")
    run("status", "--config", cp)
    run("run", "--config", cp, "export")                         # must report 'already done'

    # 4) checks: files, eval output, series == graph(mel_reference(window)) for one window
    for f in ("tags_fp32.onnx", "tags_int8.onnx", "deploy_config.json", "mel_constants.npz", "mel_basis.bin", "window.bin", "eval_tags.json"):
        assert os.path.exists(os.path.join(exp, f)), f
    dc = json.load(open(os.path.join(exp, "deploy_config.json")))
    assert dc["mode"] == "tags_only" and dc["tag_classes"] == tax.names and dc["tag_thresholds_calibrated_on_2s_windows"] == [0.3] * K
    ev = json.load(open(os.path.join(exp, "eval_tags.json")))
    assert set(ev["mAP"]) == {"fp32", "int8"}, ev["mAP"]
    from mealaudio.common.audio_np import load_segment
    from mealaudio.export.mel_reference import mel_reference
    from mealaudio.export.runtime import TagGraph
    from mealaudio.episode.series import series_index
    idx = series_index(sd)
    assert len(idx) == 6, idx
    g = TagGraph(exp, "fp32")
    x = load_segment(recs[1]["path"], 32000)
    S = np.load(idx[recs[1]["path"]])
    assert S.shape == (23, K), S.shape                            # 25 s, 3 s windows, 1 s hop
    ref = g.sess.run(None, {"mel": mel_reference(x[5 * 32000: 8 * 32000], g.consts)[None, None]})[0][0]
    assert np.abs(S[5] - ref).max() < 1e-6
    with torch.no_grad():                                         # torch model on the same window vs the exported graph
        pt = torch.sigmoid(m(torch.from_numpy(x[5 * 32000: 8 * 32000])[None])[0])[0].numpy()
    d = float(np.abs(pt - S[5]).max())
    print(f"max |torch model - exported graph + NumPy mel| on one window: {d:.2e}")
    assert d < 1e-3, d
    print("TAGS PIPELINE SMOKE TEST PASSED")
    if not a.keep:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
