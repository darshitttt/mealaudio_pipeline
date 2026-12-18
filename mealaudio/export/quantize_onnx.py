"""Static int8 (QDQ, per-channel weights) quantisation of the exported graphs, calibrated on REAL 3 s windows,
followed by a fp32-vs-int8 agreement report.

  # tags only:
  python -m mealaudio.export.quantize_onnx --tags_only --out_dir exports/tags_mn10 --tag_ckpt runs/tags_mn10_v2.1/best.pt \
      --calib_list data/tags_v2/noise_files.txt --sessions data/speaker/dipco/sessions.csv --n_calib 300
  # joint / split graphs:
  python -m mealaudio.export.quantize_onnx --out_dir export_out --split \
      --tag_ckpt runs/tags_mn10/best.pt --spk_ckpt runs/speaker_mn10/last.pt --overlap_ckpt runs/overlap_mn10/best.pt \
      --sessions data/speaker/dipco/sessions.csv data/speaker/notsofar/sessions.csv \
      --calib_list data/tags/noise_files.txt --n_calib 300

Calibration windows = half speech sessions (--sessions), half other scenes (--calib_list: one wav path per line;
use meal / kitchen / restaurant clips). Calibration data decides the activation ranges, so it must look like deployment.
The last conv/linear in front of every graph output is left in fp32 (cheap, protects the logits / embedding).
"""
import argparse
import os
import random

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                      quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process

from ..common.audio import audio_info, fix_length, load_audio
from ..speaker.data import read_sessions_csv
from .joint_net import load_joint, load_tags_net, split


def sample_windows(net, a, n):
    """n normalised log-mel windows (1,1,128,T) from sessions and extra wav lists."""
    pools = []
    if a.sessions:
        pools.append([r["audio_path"] for p in a.sessions for r in read_sessions_csv(p)])
    if a.calib_list:
        pools.append([l.strip() for l in open(a.calib_list) if l.strip()])
    assert pools, "give --sessions and/or --calib_list"
    sr, W, out = net.backbone.sr, a.win_s, []
    rng = random.Random(0)
    while len(out) < n:
        path = rng.choice(pools[len(out) % len(pools)])
        try:
            nfr, fsr = audio_info(path)
            st = rng.uniform(0, max(0.0, nfr / fsr - W))
            w = fix_length(load_audio(path, sr, st, W), int(W * sr), random_crop=False)
        except Exception:
            continue
        with torch.no_grad():
            out.append(net.backbone.mel(w[None]).unsqueeze(1))
    return out


def protected_nodes(path):
    """Names of the last Conv/Gemm/MatMul before each graph output (kept in fp32)."""
    m = onnx.load(path)
    prod = {o: n for n in m.graph.node for o in n.output}
    keep, seen = set(), set()
    for out in m.graph.output:
        stack = [out.name]
        while stack:
            t = stack.pop()
            n = prod.get(t)
            if n is None or n.name in seen:
                continue
            seen.add(n.name)
            if n.op_type in ("Conv", "Gemm", "MatMul"):
                keep.add(n.name)
            else:
                stack += list(n.input)
    return sorted(keep)


class Reader(CalibrationDataReader):
    def __init__(self, feeds):
        self.it = iter(feeds)

    def get_next(self):
        return next(self.it, None)


def quantize(fp32_path, feeds, method):
    prep = fp32_path.replace("_fp32.onnx", "_prep.onnx")
    quant_pre_process(fp32_path, prep)
    out = fp32_path.replace("_fp32.onnx", "_int8.onnx")
    m = {"minmax": CalibrationMethod.MinMax, "percentile": CalibrationMethod.Percentile,
         "entropy": CalibrationMethod.Entropy}[method]
    quantize_static(prep, out, Reader(feeds), quant_format=QuantFormat.QDQ, per_channel=True,
                    weight_type=QuantType.QInt8, activation_type=QuantType.QUInt8, calibrate_method=m,
                    op_types_to_quantize=["Conv", "Gemm", "MatMul"], nodes_to_exclude=protected_nodes(prep),
                    extra_options={"ActivationSymmetric": False, "WeightSymmetric": True})
    return out


def cos(a, b):
    a, b = a.reshape(len(a), -1), b.reshape(len(b), -1)
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--tag_ckpt", required=True)
    ap.add_argument("--spk_ckpt", default=None, help="not needed with --tags_only")
    ap.add_argument("--tags_only", action="store_true")
    ap.add_argument("--overlap_ckpt", default=None)
    ap.add_argument("--split", action="store_true")
    ap.add_argument("--sessions", nargs="*", default=[])
    ap.add_argument("--calib_list", default=None)
    ap.add_argument("--n_calib", type=int, default=300)
    ap.add_argument("--n_check", type=int, default=60, help="extra held-out windows for the agreement report")
    ap.add_argument("--win_s", type=float, default=3.0)
    ap.add_argument("--method", choices=["minmax", "percentile", "entropy"], default="minmax")
    a = ap.parse_args(argv)

    net = load_tags_net(a.tag_ckpt) if a.tags_only else load_joint(a.tag_ckpt, a.spk_ckpt, a.overlap_ckpt)
    wins = sample_windows(net, a, a.n_calib + a.n_check)
    calib, check = wins[: a.n_calib], wins[a.n_calib:]
    D = a.out_dir
    prov = ["CPUExecutionProvider"]

    if a.tags_only:
        with torch.no_grad():
            feeds = [{"mel": m.numpy()} for m in calib]
        q = quantize(os.path.join(D, "tags_fp32.onnx"), feeds, a.method)
        f, i = (ort.InferenceSession(p, providers=prov) for p in (os.path.join(D, "tags_fp32.onnx"), q))
        d = [np.abs(f.run(None, {"mel": m.numpy()})[0] - i.run(None, {"mel": m.numpy()})[0]) for m in check]
        print(f"{os.path.basename(q)}: {os.path.getsize(q) / 1e6:.2f} MB")
        print(f"agreement fp32 vs int8 on {len(check)} held-out windows: tag probs mean|diff| {np.mean([x.mean() for x in d]):.4f}, "
              f"worst single |diff| {np.max([x.max() for x in d]):.3f}")
        print("Decisive check: onnx_runner tags --precision fp32 vs int8 (mAP).")
        return
    if a.split:
        ga, gb = split(net)
        n_x = len(net.spk_taps)
        a_names = ["tag_probs"] + (["overlap_prob"] if net.ov is not None else [])
        maps = lambda m: [o.numpy() for o in ga(m)[-n_x:]]
        with torch.no_grad():
            feeds_a = [{"mel": m.numpy()} for m in calib]
            feeds_b = [{"mel": m.numpy(), **{f"map_{i}": x for i, x in zip(net.spk_taps, maps(m))}} for m in calib]
        qa = quantize(os.path.join(D, "always_on_fp32.onnx"), feeds_a, a.method)
        qb = quantize(os.path.join(D, "speaker_fp32.onnx"), feeds_b, a.method)
        fa, fb = (ort.InferenceSession(os.path.join(D, f"{n}_fp32.onnx"), providers=prov) for n in ("always_on", "speaker"))
        ia, ib = (ort.InferenceSession(p, providers=prov) for p in (qa, qb))
        rep = {"tag_max_abs": [], "tag_mean_abs": [], "ov_mean_abs": [], "emb_cos": []}
        for m in check:
            x = {"mel": m.numpy()}
            of, oi = fa.run(None, x), ia.run(None, x)
            rep["tag_max_abs"].append(np.abs(of[0] - oi[0]).max()); rep["tag_mean_abs"].append(np.abs(of[0] - oi[0]).mean())
            if net.ov is not None:
                rep["ov_mean_abs"].append(np.abs(of[1] - oi[1]).mean())
            fb_in = {"mel": x["mel"], **{f"map_{i}": v for i, v in zip(net.spk_taps, of[-n_x:])}}   # same inputs for both
            rep["emb_cos"].append(float(cos(fb.run(None, fb_in)[0], ib.run(None, fb_in)[0])[0]))
        outs = [qa, qb]
    else:
        with torch.no_grad():
            feeds = [{"mel": m.numpy()} for m in calib]
        q = quantize(os.path.join(D, "joint_fp32.onnx"), feeds, a.method)
        f, i = (ort.InferenceSession(p, providers=prov) for p in (os.path.join(D, "joint_fp32.onnx"), q))
        rep = {"tag_max_abs": [], "tag_mean_abs": [], "ov_mean_abs": [], "emb_cos": []}
        for m in check:
            of, oi = f.run(None, {"mel": m.numpy()}), i.run(None, {"mel": m.numpy()})
            rep["tag_max_abs"].append(np.abs(of[0] - oi[0]).max()); rep["tag_mean_abs"].append(np.abs(of[0] - oi[0]).mean())
            rep["emb_cos"].append(float(cos(of[1], oi[1])[0]))
            if net.ov is not None:
                rep["ov_mean_abs"].append(np.abs(of[2] - oi[2]).mean())
        outs = [q]
    for p in outs:
        print(f"{os.path.basename(p)}: {os.path.getsize(p) / 1e6:.2f} MB")
    print(f"agreement fp32 vs int8 on {len(check)} held-out windows:")
    print(f"  tag probs      mean|diff| {np.mean(rep['tag_mean_abs']):.4f}   worst single |diff| {np.max(rep['tag_max_abs']):.3f}")
    if rep["ov_mean_abs"]:
        print(f"  overlap probs  mean|diff| {np.mean(rep['ov_mean_abs']):.4f}")
    print(f"  embedding cos  mean {np.mean(rep['emb_cos']):.4f}   min {np.min(rep['emb_cos']):.4f}   (want mean > 0.98)")
    print("These are agreement numbers, not accuracy. The decisive check is DER / tag mAP with the int8 graphs "
          "(mealaudio.export.onnx_runner).")


if __name__ == "__main__":
    main()
