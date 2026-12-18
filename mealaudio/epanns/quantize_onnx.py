"""Static int8 (QDQ, per-channel weights) quantisation of the E-PANNs graph + fp32-vs-int8 agreement report.

  python -m mealaudio.epanns.quantize_onnx --export_dir exports/tags_epanns --calib_list data/tags_v2/noise_files.txt \
      --sessions data/speaker/dipco/sessions.csv --n_calib 200

The in-graph front end (conv-based STFT, power, mel matrix, log) is NEVER quantised (regex --exclude_regex), nor is the last
layer before the output. Calibration windows (3 s waveforms) come from --sessions (audio_path column) and/or --calib_list
(one audio path per line); use audio that looks like deployment (meal sounds + speech + quiet).
The decisive comparison is task accuracy: python -m mealaudio.export.eval_onnx --precision both ...
"""
import argparse
import csv
import json
import os
import random
import re

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

from ..common.audio_np import audio_duration, load_segment


class Reader(CalibrationDataReader):
    def __init__(self, feeds, name):
        self.it, self.name = iter(feeds), name

    def get_next(self):
        w = next(self.it, None)
        return None if w is None else {self.name: w}


def sample_windows(paths, sr, win_s, n, seed=0):
    rng, out = random.Random(seed), []
    while len(out) < n:
        p = rng.choice(paths)
        try:
            dur = audio_duration(p)
            x = load_segment(p, sr, rng.uniform(0, max(0.0, dur - win_s)), win_s)
        except Exception:
            continue
        if len(x) < int(win_s * sr):
            x = np.pad(x, (0, int(win_s * sr) - len(x)))
        out.append(x[None, : int(win_s * sr)].astype(np.float32))
    return out


def protected_nodes(model: onnx.ModelProto, regex: str):
    prod = {o: n for n in model.graph.node for o in n.output}
    keep, seen = set(), set()
    for n in model.graph.node:                                   # front end by name
        if re.search(regex, n.name) and n.op_type in ("Conv", "MatMul", "Gemm"):
            keep.add(n.name)
    for out in model.graph.output:                               # last compute node before every output
        stack = [out.name]
        while stack:
            t = stack.pop(); n = prod.get(t)
            if n is None or n.name in seen:
                continue
            seen.add(n.name)
            if n.op_type in ("Conv", "Gemm", "MatMul"):
                keep.add(n.name)
            else:
                stack += list(n.input)
    return sorted(keep)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--export_dir", required=True)
    ap.add_argument("--sessions", nargs="*", default=[])
    ap.add_argument("--calib_list", default=None)
    ap.add_argument("--n_calib", type=int, default=200)
    ap.add_argument("--n_check", type=int, default=40)
    ap.add_argument("--method", choices=["minmax", "percentile", "entropy"], default="minmax")
    ap.add_argument("--exclude_regex", default=r"(stft|spectrogram|logmel)", help="node-name regex of Conv/MatMul/Gemm nodes kept in fp32")
    a = ap.parse_args(argv)
    cfg = json.load(open(os.path.join(a.export_dir, "deploy_config.json")))
    sr, win_s = cfg["sample_rate"], cfg["window_s"]
    paths = [r["audio_path"] for s in a.sessions for r in csv.DictReader(open(s, newline=""))]
    if a.calib_list:
        paths += [l.strip() for l in open(a.calib_list) if l.strip()]
    assert paths, "give --sessions and/or --calib_list"
    wins = sample_windows(paths, sr, win_s, a.n_calib + a.n_check)
    calib, check = wins[: a.n_calib], wins[a.n_calib:]

    fp32 = os.path.join(a.export_dir, "tags_fp32.onnx")
    prep = fp32.replace("_fp32.onnx", "_prep.onnx")
    quant_pre_process(fp32, prep)
    keep = protected_nodes(onnx.load(prep), a.exclude_regex)
    print(f"{len(keep)} nodes kept in fp32:", keep[:6], "..." if len(keep) > 6 else "")
    out = fp32.replace("_fp32.onnx", "_int8.onnx")
    quantize_static(prep, out, Reader(calib, cfg["input"]["name"]), quant_format=QuantFormat.QDQ, per_channel=True,
                    weight_type=QuantType.QInt8, activation_type=QuantType.QUInt8,
                    calibrate_method={"minmax": CalibrationMethod.MinMax, "percentile": CalibrationMethod.Percentile, "entropy": CalibrationMethod.Entropy}[a.method],
                    op_types_to_quantize=["Conv", "Gemm", "MatMul"], nodes_to_exclude=keep,
                    extra_options={"ActivationSymmetric": False, "WeightSymmetric": True})
    so = ort.SessionOptions(); so.intra_op_num_threads = 4
    f, q = (ort.InferenceSession(p, so, providers=["CPUExecutionProvider"]) for p in (fp32, out))
    d = [np.abs(f.run(None, {cfg["input"]["name"]: w})[0] - q.run(None, {cfg["input"]["name"]: w})[0]) for w in check]
    print(f"{os.path.basename(out)}: {os.path.getsize(out) / 1e6:.1f} MB (fp32 {os.path.getsize(fp32) / 1e6:.1f} MB)")
    print(f"agreement fp32 vs int8 on {len(check)} held-out windows: tag probs mean|diff| {np.mean([x.mean() for x in d]):.4f}, "
          f"worst single |diff| {np.max([x.max() for x in d]):.3f}")
    print("Decisive check: python -m mealaudio.export.eval_onnx --precision both ... (mAP fp32 vs int8)")


if __name__ == "__main__":
    main()
