"""Audio recordings -> per-second tag-probability series with an EXPORTED tags graph (= exactly what the phone computes).
Works for both export kinds: EfficientAT tags-only graphs (mel input + NumPy front end) and E-PANNs graphs (waveform input).
Torch-free: numpy, scipy, soundfile, onnxruntime. Resumable: existing .npy files are kept.

  python -m mealaudio.episode.extract_series --labels labels/labels_matched.csv --export_dir exports/tags_mn10 \
      --precision fp32 --out_dir data/episodes/series_mn10 --workers 4

labels.csv columns:  audio_path,label[,start_s,end_s,group,subtype]  (see README). Every distinct audio_path is processed whole;
the labelled ranges are applied later by train_episode / compare_models.
Output: <out_dir>/<file_id>.npy (frames x K float32; frame f = tag window starting at f*hop_s), index.csv, series_meta.json.
series_meta.json records the class list and the sha256 of the graph, so later steps can refuse mismatched series.
"""
import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ..common.audio_np import load_segment
from ..common.io import file_id, sha256_file
from ..common.labels import read_labels
from ..export.runtime import TagGraph, graph_path, load_deploy_config

_S = {}


def init_worker(export_dir, precision, threads, batch):
    _S["g"] = TagGraph(export_dir, precision, threads, batch)


def process(args):
    path, out = args
    if os.path.exists(out):
        return path, out, int(np.load(out, mmap_mode="r").shape[0]), None
    g = _S["g"]
    S = g.series(load_segment(path, g.sr))
    if len(S) == 0:
        return path, None, 0, "shorter than one window"
    np.save(out, S)
    return path, out, len(S), None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--export_dir", required=True, help="tags export: tags_<precision>.onnx + deploy_config.json (+ mel_constants.npz)")
    ap.add_argument("--precision", choices=["fp32", "int8"], default="fp32")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--threads", type=int, default=1, help="onnxruntime threads per worker")
    ap.add_argument("--batch", type=int, default=8, help="windows per run for graphs with a dynamic batch axis (E-PANNs)")
    a = ap.parse_args(argv)
    cfg = load_deploy_config(a.export_dir)
    model = graph_path(a.export_dir, a.precision)
    sha = sha256_file(model)
    os.makedirs(a.out_dir, exist_ok=True)
    meta_p = os.path.join(a.out_dir, "series_meta.json")
    if os.path.exists(meta_p):
        old = json.load(open(meta_p))
        assert old.get("tag_model_sha256") == sha and old.get("classes") == cfg["tag_classes"], (
            f"{a.out_dir} holds series of a DIFFERENT graph ({old.get('tag_model_sha256', '?')[:12]} vs {sha[:12]}): "
            "use a new --out_dir (cached .npy files would otherwise be mixed)")
    paths = sorted({r["audio_path"] for r in read_labels(a.labels)})
    jobs = [(p, os.path.join(a.out_dir, file_id(p) + ".npy")) for p in paths]
    rows = []
    with ProcessPoolExecutor(a.workers, initializer=init_worker, initargs=(a.export_dir, a.precision, a.threads, a.batch)) as ex:
        for i, (p, out, n, err) in enumerate(ex.map(process, jobs)):
            print(f"[{i + 1}/{len(jobs)}] {p}: " + (f"{n} frames ({n * cfg['hop_s'] / 60:.1f} min)" if out else f"SKIPPED ({err})"))
            if out:
                rows.append({"audio_path": p, "npy": out, "n_frames": n})
    # keep series of files from earlier runs (other labels files) in the index
    idx_p = os.path.join(a.out_dir, "index.csv")
    if os.path.exists(idx_p):
        seen = {r["audio_path"] for r in rows}
        rows += [r for r in csv.DictReader(open(idx_p, newline="")) if r["audio_path"] not in seen and os.path.exists(r["npy"])]
    with open(idx_p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["audio_path", "npy", "n_frames"])
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: r["audio_path"]))
    json.dump({"classes": cfg["tag_classes"], "frame_hop_s": cfg["hop_s"], "window_s": cfg["window_s"], "precision": a.precision,
               "mode": cfg.get("mode"), "export_dir": os.path.abspath(a.export_dir), "tag_model_sha256": sha},
              open(meta_p, "w"), indent=1)
    print(f"{len(rows)} series in {a.out_dir}")


if __name__ == "__main__":
    main()
