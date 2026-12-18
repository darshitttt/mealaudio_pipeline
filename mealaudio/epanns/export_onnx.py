"""Export E-PANNs to ONNX: waveform (B, N@32 kHz) -> tag probabilities of YOUR taxonomy (B, K). The log-mel front end is inside the graph.

  python -m mealaudio.epanns.export_onnx --ckpt E-PANNs.pth --impl repo --repo_dir /path/to/E-PANNs --model_import "models:Cnn14_pruned" \
      --classes configs/classes/meal22.txt --out_dir exports/tags_epanns [--head_ckpt runs/epanns_head/head.pt] [--dynamic_batch]

Head: by default the K output units are the matching rows of the pretrained 527-way AudioSet layer (zero-shot, no training).
With --head_ckpt (from train_head.py) a head fine-tuned on your data replaces it. Outputs in out_dir:
  tags_fp32.onnx   deploy_config.json (class names/groups, thresholds; mode 'tags_wave')
Thresholds start at 0.5, or keep the calibrated ones of an earlier export with the same classes; calibrate with
mealaudio.export.eval_onnx --calibrate on the VAL manifest. Series: mealaudio.episode.extract_series (handles this graph too).
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
from torch.utils.flop_counter import FlopCounterMode

from ..tags.ontology import AudioSetOntology, Taxonomy
from .model import add_model_args, load_model


class EpannsTags(nn.Module):
    def __init__(self, model: nn.Module, rows, head: nn.Module = None):
        super().__init__()
        self.model, self.head = model, head
        self.register_buffer("rows", torch.tensor(rows, dtype=torch.long))

    def forward(self, wave):
        out = self.model(wave)
        if self.head is None:
            return out["clipwise_output"].index_select(1, self.rows)
        return torch.sigmoid(self.head(out["embedding"]))


def build(args, tax: Taxonomy):
    model = load_model(args.impl, args.ckpt, args.repo_dir, args.model_import, args.ctor_json, args.ckpt_key)
    head = None
    if getattr(args, "head_ckpt", None):
        ck = torch.load(args.head_ckpt, map_location="cpu")
        assert ck["classes"] == tax.names, "head was trained for a different class list / order than --classes"
        w = ck["head"]["weight"]
        head = nn.Linear(w.shape[1], w.shape[0]); head.load_state_dict(ck["head"])
    return EpannsTags(model, [c.idx527 for c in tax.classes], head).eval()


def main(argv=None):
    ap = argparse.ArgumentParser()
    add_model_args(ap)
    ap.add_argument("--classes", required=True)
    ap.add_argument("--head_ckpt", default=None)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--win_s", type=float, default=3.0)
    ap.add_argument("--hop_s", type=float, default=1.0)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--dynamic_batch", action="store_true", help="allow batches of windows (faster series extraction); keep off for the phone")
    a = ap.parse_args(argv)
    os.makedirs(a.out_dir, exist_ok=True)
    tax = Taxonomy.from_file(a.classes, AudioSetOntology())
    net = build(a, tax)
    sr = 32000
    wave = 0.1 * torch.randn(1, int(a.win_s * sr))
    path = os.path.join(a.out_dir, "tags_fp32.onnx")
    kw = {"dynamic_axes": {"wave": {0: "batch"}, "tag_probs": {0: "batch"}}} if a.dynamic_batch else {}
    torch.onnx.export(net, (wave,), path, input_names=["wave"], output_names=["tag_probs"], opset_version=a.opset,
                      dynamo=False, do_constant_folding=True, **kw)
    import onnx
    import onnxruntime as ort
    onnx.checker.check_model(onnx.load(path))
    so = ort.SessionOptions(); so.intra_op_num_threads = 4
    sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    w2 = 0.1 * torch.randn(1, wave.shape[1])
    with torch.no_grad():
        ref = net(w2).numpy()
    print("max |torch - onnxruntime| tag_probs:", float(np.abs(ref - sess.run(None, {"wave": w2.numpy()})[0]).max()))
    with FlopCounterMode(display=False) as f, torch.no_grad():
        net(wave)
    print(f"params {sum(p.numel() for p in net.parameters()) / 1e6:.2f} M | {f.get_total_flops() / 2e6:.0f} MMAC per {a.win_s:.1f} s window | "
          f"{path} {os.path.getsize(path) / 1e6:.1f} MB")

    cfg_path = os.path.join(a.out_dir, "deploy_config.json")
    thr = [0.5] * len(tax)
    if os.path.exists(cfg_path):
        old = json.load(open(cfg_path))
        if old.get("tag_classes") == tax.names:
            thr = old["tag_thresholds_calibrated_on_2s_windows"]
            print("kept the thresholds of the existing deploy_config.json")
    cfg = {"mode": "tags_wave", "backbone": "epanns_cnn14_pruned", "head": "fine_tuned" if a.head_ckpt else "pretrained_audioset_rows",
           "sample_rate": sr, "window_s": a.win_s, "hop_s": a.hop_s, "input": {"name": "wave", "shape": [1, int(a.win_s * sr)]},
           "dynamic_batch": bool(a.dynamic_batch), "outputs": ["tag_probs"], "tag_classes": tax.names,
           "tag_groups": [c.group for c in tax.classes],
           "speech_index": tax.names.index("Speech") if "Speech" in tax.names else -1,
           "tag_thresholds_calibrated_on_2s_windows": thr}
    json.dump(cfg, open(cfg_path, "w"), indent=1)


if __name__ == "__main__":
    main()
