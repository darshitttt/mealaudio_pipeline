"""Latency benchmark of the exported graphs on THIS machine (a proxy; the phone numbers come from the Android app).

  python -m mealaudio.export.bench_onnx --export_dir exports/tags_mn10 --threads 1 2 4
Tags-only exports (mel or waveform input, see deploy_config 'mode') report the single graph; joint / split exports report per-graph median / p95 latency, real-time factor (latency / hop) and the duty-cycled average cost per
second of audio:  (always-on + p_speech * speaker) / hop.
"""
import argparse
import json
import os
import time

import numpy as np
import onnxruntime as ort


def bench(path, feeds, threads, n, warm=10):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    for _ in range(warm):
        s.run(None, feeds)
    t = []
    for _ in range(n):
        t0 = time.perf_counter()
        s.run(None, feeds)
        t.append((time.perf_counter() - t0) * 1000)
    return np.median(t), np.percentile(t, 95), s


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--export_dir", required=True)
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--p_speech", type=float, default=0.4, help="assumed share of windows with speech")
    a = ap.parse_args(argv)
    cfg = json.load(open(os.path.join(a.export_dir, "deploy_config.json")))
    hop = cfg["hop_s"]
    rng = np.random.default_rng(0)
    shape = cfg["input"]["shape"]
    name = cfg["input"]["name"]
    x = (rng.standard_normal(shape) * (0.1 if name == "wave" else 0.3)).astype(np.float32)
    mel = x
    print(f"window {cfg['window_s']} s, hop {hop} s  | CPU provider on this machine, not a phone")
    for prec in ("fp32", "int8"):
        pa = os.path.join(a.export_dir, f"always_on_{prec}.onnx")
        pt = os.path.join(a.export_dir, f"tags_{prec}.onnx")
        for th in a.threads:
            if os.path.exists(pt):
                m, p95, _ = bench(pt, {name: x}, th, a.n)
                print(f"{prec} threads={th}: tags-only {m:.1f} ms (p95 {p95:.1f}) -> real-time factor {m / hop / 1000:.4f} at hop {hop} s")
            elif os.path.exists(pa):
                ma, pa95, sa = bench(pa, {"mel": mel}, th, a.n)
                outs = dict(zip([o.name for o in sa.get_outputs()], sa.run(None, {"mel": mel})))
                pb = os.path.join(a.export_dir, f"speaker_{prec}.onnx")
                mb, pb95, _ = bench(pb, {"mel": mel, **{k: v for k, v in outs.items() if k.startswith("map_")}}, th, a.n)
                avg = (ma + a.p_speech * mb) / hop
                print(f"{prec} threads={th}: always-on {ma:.1f} ms (p95 {pa95:.1f}) | speaker {mb:.1f} ms (p95 {pb95:.1f}) | "
                      f"duty-cycled avg {avg:.1f} ms per second of audio (real-time factor {avg / 1000:.3f}) | no-cascade {(ma + mb) / hop:.1f} ms/s")
            else:
                pj = os.path.join(a.export_dir, f"joint_{prec}.onnx")
                if os.path.exists(pj):
                    m, p95, _ = bench(pj, {"mel": mel}, th, a.n)
                    print(f"{prec} threads={th}: joint {m:.1f} ms (p95 {p95:.1f}) -> {m / hop:.1f} ms per second of audio")


if __name__ == "__main__":
    main()
