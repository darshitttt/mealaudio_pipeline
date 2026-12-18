"""Export the joint network (tag + speaker + overlap) to ONNX, check it against PyTorch, write the deployment files.

  # tags only (the deployed path):
  python -m mealaudio.export.export_onnx --tags_only --tag_ckpt runs/tags_mn10_v2.1/best.pt --out_dir exports/tags_mn10
  # joint tag + speaker + overlap graph (diarization track):
  python -m mealaudio.export.export_onnx --tag_ckpt runs/tags_mn10/best.pt --spk_ckpt runs/speaker_mn10/last.pt \
      --overlap_ckpt runs/overlap_mn10/best.pt --out_dir export_out --win_s 3.0 \
      --speech_thr 0.2 --overlap_thr 0.66 --cluster_thr 0.8 --merge_min_frac 0.05

Outputs in out_dir:  joint_fp32.onnx   mel_constants.npz   mel_basis.bin   window.bin   deploy_config.json
"""
import argparse
import json
import os

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

from ..common.backbone import Backbone
from .joint_net import load_joint, load_tags_net, split
from .mel_reference import make_constants, parity

OUT_NAMES = ["tag_probs", "spk_emb", "overlap_prob"]


def example_mel(net, win_s: float) -> torch.Tensor:
    bb = net.backbone
    w = 0.1 * torch.randn(1, int(win_s * bb.sr))
    with torch.no_grad():
        return bb.mel(w).unsqueeze(1)                    # (1,1,128,T)


def count_params(net):
    parts = {"backbone(features)": net.features, "tag_head": net.tag_head, "speaker_branch": net.spk}
    if net.ov is not None:
        parts["overlap_head"] = net.ov
    return {k: sum(p.numel() for p in m.parameters()) / 1e6 for k, m in parts.items()}


def count_macs(net, mel) -> float:
    with FlopCounterMode(display=False) as f, torch.no_grad():
        net(mel)
    return f.get_total_flops() / 2 / 1e6                 # MMACs per window


def export_split(net, mel, a, ort):
    ga, gb = split(net)
    with torch.no_grad():
        outs_a = ga(mel)
    n_extra = len(net.spk_taps)
    a_names = ["tag_probs"] + (["overlap_prob"] if net.ov is not None else []) + [f"map_{i}" for i in net.spk_taps]
    b_inputs = ["mel"] + [f"map_{i}" for i in net.spk_taps]
    pa, pb = os.path.join(a.out_dir, "always_on_fp32.onnx"), os.path.join(a.out_dir, "speaker_fp32.onnx")
    torch.onnx.export(ga, (mel,), pa, input_names=["mel"], output_names=a_names, opset_version=a.opset, dynamo=False)
    torch.onnx.export(gb, (mel, *outs_a[-n_extra:]), pb, input_names=b_inputs, output_names=["spk_emb"],
                      opset_version=a.opset, dynamo=False)
    sa = ort.InferenceSession(pa, providers=["CPUExecutionProvider"])
    sb = ort.InferenceSession(pb, providers=["CPUExecutionProvider"])
    m2 = example_mel(net, a.win_s)
    with torch.no_grad():
        ra, rb = ga(m2), gb(m2, *ga(m2)[-n_extra:])
    oa = sa.run(None, {"mel": m2.numpy()})
    ob = sb.run(None, {"mel": m2.numpy(), **{n: o for n, o in zip(b_inputs[1:], oa[-n_extra:])}})[0]
    print("split graphs, max |torch - onnxruntime|:",
          {n: float(np.abs(r.numpy() - o).max()) for n, r, o in zip(a_names[:-n_extra], ra, oa)},
          "spk_emb", float(np.abs(rb.numpy() - ob).max()))
    for pth, g, ins in ((pa, ga, (mel,)), (pb, gb, (mel, *outs_a[-n_extra:]))):
        with FlopCounterMode(display=False) as f, torch.no_grad():
            g(*ins)
        print(f"  {os.path.basename(pth)}: {os.path.getsize(pth) / 1e6:.2f} MB, {f.get_total_flops() / 2e6:.1f} MMAC per window")


def export_tags_only(a):
    net = load_tags_net(a.tag_ckpt)
    mel = example_mel(net, a.win_s)
    path = os.path.join(a.out_dir, "tags_fp32.onnx")
    torch.onnx.export(net, (mel,), path, input_names=["mel"], output_names=["tag_probs"], opset_version=a.opset,
                      dynamo=False, do_constant_folding=True)
    import onnx
    import onnxruntime as ort
    onnx.checker.check_model(onnx.load(path))
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    m2 = example_mel(net, a.win_s)
    with torch.no_grad():
        ref = net(m2).numpy()
    print("max |torch - onnxruntime| tag_probs:", float(np.abs(ref - sess.run(None, {"mel": m2.numpy()})[0]).max()))
    consts = make_constants(net.backbone)
    np.savez(os.path.join(a.out_dir, "mel_constants.npz"), **consts)
    consts["mel_basis"].astype("<f4").tofile(os.path.join(a.out_dir, "mel_basis.bin"))
    consts["window"].astype("<f4").tofile(os.path.join(a.out_dir, "window.bin"))
    print("mel numpy-vs-torch max diff:", parity(net.backbone, consts, a.win_s))
    names = net.class_names
    cfg = {"mode": "tags_only", "backbone": net.backbone.name, "tag_checkpoint": os.path.abspath(a.tag_ckpt),
           "sample_rate": net.backbone.sr, "window_s": a.win_s, "hop_s": a.hop_s,
           "mel_frames": int(mel.shape[-1]), "input": {"name": "mel", "shape": list(mel.shape)}, "outputs": ["tag_probs"],
           "tag_classes": names, "tag_groups": net.class_groups,
           "speech_index": names.index("Speech") if "Speech" in names else -1,
           "tag_thresholds_calibrated_on_2s_windows": net.tag_thresholds.tolist()}
    json.dump(cfg, open(os.path.join(a.out_dir, "deploy_config.json"), "w"), indent=1)
    with FlopCounterMode(display=False) as f, torch.no_grad():
        net(mel)
    print(f"params (M): {sum(p.numel() for p in net.parameters()) / 1e6:.2f} | MACs per {a.win_s:.1f} s window: "
          f"{f.get_total_flops() / 2e6:.1f} M | file: {path}  {os.path.getsize(path) / 1e6:.2f} MB")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag_ckpt", required=True)
    ap.add_argument("--spk_ckpt", default=None, help="not needed with --tags_only")
    ap.add_argument("--tags_only", action="store_true", help="export only the tag head: tags_fp32.onnx (mel -> tag_probs)")
    ap.add_argument("--overlap_ckpt", default=None)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--win_s", type=float, default=3.0)
    ap.add_argument("--hop_s", type=float, default=1.0)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--split", action="store_true",
                    help="export two graphs: always_on.onnx (every window) + speaker.onnx (only when Speech is detected)")
    ap.add_argument("--speech_thr", type=float, default=0.2)
    ap.add_argument("--overlap_thr", type=float, default=0.5)
    ap.add_argument("--cluster_thr", type=float, default=0.8)
    ap.add_argument("--merge_min_frac", type=float, default=0.05)
    a = ap.parse_args(argv)
    os.makedirs(a.out_dir, exist_ok=True)
    if a.tags_only:
        return export_tags_only(a)
    assert a.spk_ckpt, "--spk_ckpt is required unless --tags_only"

    net = load_joint(a.tag_ckpt, a.spk_ckpt, a.overlap_ckpt)
    mel = example_mel(net, a.win_s)
    names = OUT_NAMES if net.ov is not None else OUT_NAMES[:2]
    onnx_path = os.path.join(a.out_dir, "joint_fp32.onnx")
    with torch.no_grad():
        ref = net(mel)
    torch.onnx.export(net, (mel,), onnx_path, input_names=["mel"], output_names=names, opset_version=a.opset,
                      dynamo=False, do_constant_folding=True)
    import onnx
    onnx.checker.check_model(onnx.load(onnx_path))

    # ---- numerical check: ONNX Runtime vs PyTorch on a different random window
    import onnxruntime as ort
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    mel2 = example_mel(net, a.win_s)
    with torch.no_grad():
        ref = net(mel2)
    out = sess.run(None, {"mel": mel2.numpy()})
    diffs = {n: float(np.abs(r.numpy() - o).max()) for n, r, o in zip(names, ref, out)}
    print("max |torch - onnxruntime| per output:", diffs)

    if a.split:
        export_split(net, mel, a, ort)

    # ---- front-end constants for the Kotlin/C++ port + parity of the numpy reference
    consts = make_constants(net.backbone)
    np.savez(os.path.join(a.out_dir, "mel_constants.npz"), **consts)
    # raw little-endian float32 files for Android (Kotlin cannot read .npz): (128,513) row-major + 1024 window
    consts["mel_basis"].astype("<f4").tofile(os.path.join(a.out_dir, "mel_basis.bin"))
    consts["window"].astype("<f4").tofile(os.path.join(a.out_dir, "window.bin"))
    print("mel numpy-vs-torch max diff:", parity(net.backbone, consts, a.win_s))

    cfg = {"sample_rate": net.backbone.sr, "window_s": a.win_s, "hop_s": a.hop_s, "mel_frames": int(mel.shape[-1]),
           "input": {"name": "mel", "shape": list(mel.shape)}, "outputs": names,
           "tag_classes": net.class_names, "tag_groups": net.class_groups, "speaker_taps": net.spk_taps,
           "speech_index": net.class_names.index("Speech"),
           "speech_threshold": a.speech_thr, "tag_thresholds_calibrated_on_2s_windows": net.tag_thresholds.tolist(),
           "overlap_threshold": a.overlap_thr if net.ov is not None else None,
           "overlap_frames_per_window": int(ref[2].shape[-1]) if net.ov is not None else None,
           "overlap_frame_s": 0.04, "embedding_dim": int(ref[1].shape[-1]),
           "clustering": {"method": "agglomerative-average-cosine", "distance_threshold": a.cluster_thr,
                          "center_embeddings_per_session": True, "merge_clusters_below_fraction": a.merge_min_frac},
           "mel_constants": "mel_constants.npz (see mel_reference.py for the exact recipe)"}
    json.dump(cfg, open(os.path.join(a.out_dir, "deploy_config.json"), "w"), indent=1)

    print("params (M):", {k: round(v, 3) for k, v in count_params(net).items()})
    macs = count_macs(net, mel)
    print(f"MACs per {a.win_s:.1f} s window: {macs:.1f} M  ->  {macs / a.hop_s:.1f} MMAC per second of audio at hop {a.hop_s} s")
    print(f"file: {onnx_path}  {os.path.getsize(onnx_path) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
