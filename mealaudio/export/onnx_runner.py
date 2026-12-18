"""Run the EXPORTED graphs (fp32 or int8) through the same evaluation code as the PyTorch models.
Uses mel_reference.py (NumPy) for the front end, i.e. exactly what the phone will compute.

  # diarization DER with the exported graphs (compare fp32 vs int8!)
  python -m mealaudio.export.onnx_runner diarize --export_dir export_out --precision int8 \
      --sessions data/speaker/dipco/sessions.csv data/speaker/notsofar/sessions.csv \
      --tune_split dev --eval_split eval --vad tag --thresholds 0.6 0.7 0.8 0.9 1.0

  # tag mAP with the exported always-on graph
  python -m mealaudio.export.onnx_runner tags --export_dir exports/tags_mn10 --precision int8 \
      --manifest data/tags_v2/eval.jsonl --window_s 3.0 --hop_s 1.5
(For comparing tag models, prefer mealaudio.export.eval_onnx: same protocol for mn* and E-PANNs exports.)
"""
import argparse
import json
import os
import time

import numpy as np
import onnxruntime as ort
import torch

from .mel_reference import mel_reference


class OnnxRunner:
    """Drop-in for diarize.JointRunner (same attributes / run_windows output)."""

    def __init__(self, export_dir: str, precision: str = "int8", threads: int = 4, cascade: bool = True):
        self.cfg = json.load(open(os.path.join(export_dir, "deploy_config.json")))
        self.consts = dict(np.load(os.path.join(export_dir, "mel_constants.npz")))
        self.sr = self.cfg["sample_rate"]
        self.speech_idx, self.speech_thr = self.cfg["speech_index"], self.cfg.get("speech_threshold", 0.2)
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        P = ["CPUExecutionProvider"]
        f = lambda n: os.path.join(export_dir, f"{n}_{precision}.onnx")
        self.tags_only = self.cfg.get("mode") == "tags_only"
        self.split = (not self.tags_only) and os.path.exists(f("always_on"))
        if self.tags_only:
            self.st = ort.InferenceSession(f("tags"), so, providers=P)
        elif self.split:
            self.sa, self.sb = ort.InferenceSession(f("always_on"), so, providers=P), ort.InferenceSession(f("speaker"), so, providers=P)
        else:
            self.sj = ort.InferenceSession(f("joint"), so, providers=P)
        self.cascade, self.stats = cascade, {"windows": 0, "speaker_runs": 0, "t_a": 0.0, "t_b": 0.0}
        self.has_ov = self.cfg.get("overlap_threshold") is not None
        self.emb_dim = self.cfg.get("embedding_dim", 0)

    def window(self, w: np.ndarray):
        mel = mel_reference(w, self.consts)[None, None]                       # (1,1,128,T)
        if self.tags_only:
            return self.st.run(None, {"mel": mel})[0][0], np.zeros(0, np.float32), None
        if not self.split:
            o = self.sj.run(None, {"mel": mel})
            return o[0][0], o[1][0], (o[2][0] if self.has_ov else None)
        t = time.perf_counter()
        names = [x.name for x in self.sa.get_outputs()]
        o = dict(zip(names, self.sa.run(None, {"mel": mel})))
        self.stats["t_a"] += time.perf_counter() - t
        tag = o["tag_probs"][0]
        emb = np.zeros(self.emb_dim, np.float32)
        if (not self.cascade) or tag[self.speech_idx] >= self.speech_thr:
            t = time.perf_counter()
            feeds = {"mel": mel, **{k: v for k, v in o.items() if k.startswith("map_")}}
            emb = self.sb.run(None, feeds)[0][0]
            self.stats["t_b"] += time.perf_counter() - t
            self.stats["speaker_runs"] += 1
        self.stats["windows"] += 1
        return tag, emb, (o["overlap_prob"][0] if self.has_ov else None)

    def run_windows(self, wav: torch.Tensor, win_s: float = None, hop_s: float = None, batch: int = 0):
        win_s, hop_s = win_s or self.cfg["window_s"], hop_s or self.cfg["hop_s"]
        w, h = int(win_s * self.sr), int(hop_s * self.sr)
        x = wav.numpy()
        if len(x) < w:
            x = np.pad(x, (0, w - len(x)))
        starts = np.arange(0, len(x) - w + 1, h)
        res = [self.window(x[s:s + w]) for s in starts]
        return {"starts": starts / self.sr, "emb": np.stack([r[1] for r in res]),
                "speech_prob": np.array([r[0][self.speech_idx] for r in res]),
                "tag_probs": np.stack([r[0] for r in res]),
                "overlap": np.stack([r[2] for r in res]) if self.has_ov else None, "win_s": win_s, "hop_s": hop_s}


def cmd_diarize(a):
    from ..speaker.data import read_sessions_csv
    from ..speaker.diarize import evaluate, prepare_session
    r = OnnxRunner(a.export_dir, a.precision, a.threads, cascade=not a.no_cascade)
    rows = [x for p in a.sessions for x in read_sessions_csv(p)]
    prep = lambda rs: [prepare_session(r, x, a.max_s, a.win_s or r.cfg["window_s"], a.hop_s or r.cfg["hop_s"]) for x in rs]
    gk = {"speech_thr": a.speech_thr if a.speech_thr is not None else r.speech_thr}
    tune = [x for x in rows if (a.tune_groups and x["group_id"] in a.tune_groups) or (not a.tune_groups and x["split"] == a.tune_split)]
    best = a.thresholds[len(a.thresholds) // 2]
    if tune:
        tab = evaluate(prep(tune), r, a.thresholds, a.vad, a.method, **gk)
        best = min(a.thresholds, key=lambda t: tab[t]["DER"]["DER"])
        print(f"tuned threshold on {len(tune)} sessions: {best}  (DER {tab[best]['DER']['DER']:.3f})")
    tab = evaluate(prep([x for x in rows if x["split"] == a.eval_split]), r, [best], a.vad, a.method, **gk)
    print(json.dumps({str(k): v for k, v in tab.items()}, indent=1))
    s = r.stats
    if s["windows"]:
        print(f"speaker graph ran on {100 * s['speaker_runs'] / s['windows']:.1f}% of windows "
              f"(always-on {1000 * s['t_a'] / s['windows']:.1f} ms/window, speaker {1000 * s['t_b'] / max(s['speaker_runs'], 1):.1f} ms/run on this machine)")


def cmd_tags(a):
    from ..common.io import read_jsonl
    from ..tags.data import TagDataset
    from ..tags.evaluate import metrics
    r = OnnxRunner(a.export_dir, a.precision, a.threads)
    names = r.cfg["tag_classes"]
    ds = TagDataset(read_jsonl(a.manifest), len(names), sr=r.sr, clip_s=a.clip_s, train=False)
    P, Y = [], []
    for i in range(len(ds)):
        wav, y, *_ = ds[i]
        res = r.run_windows(wav, a.window_s, a.hop_s)
        p = np.sort(res["tag_probs"], axis=0)[::-1][:2].mean(0)                    # mean of the top-2 windows
        P.append(p); Y.append(y.numpy())
    m = metrics(np.stack(P), np.stack(Y), names)
    print(f"{a.precision}: mAP={m['mAP']:.4f}")
    print(json.dumps({k: round(v, 3) for k, v in m["AP"].items()}))


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("diarize", "tags"):
        p = sub.add_parser(name)
        p.add_argument("--export_dir", required=True)
        p.add_argument("--precision", choices=["fp32", "int8"], default="int8")
        p.add_argument("--threads", type=int, default=4)
        if name == "diarize":
            p.add_argument("--sessions", nargs="+", required=True)
            p.add_argument("--tune_split", default=None)
            p.add_argument("--tune_groups", nargs="*", default=None)
            p.add_argument("--eval_split", required=True)
            p.add_argument("--vad", choices=["oracle", "tag"], default="tag")
            p.add_argument("--method", default="agglomerative")
            p.add_argument("--thresholds", type=float, nargs="+", default=[0.6, 0.7, 0.8, 0.9, 1.0])
            p.add_argument("--speech_thr", type=float, default=None)
            p.add_argument("--win_s", type=float, default=None)
            p.add_argument("--hop_s", type=float, default=None)
            p.add_argument("--max_s", type=float, default=None)
            p.add_argument("--no_cascade", action="store_true", help="run the speaker graph on every window")
        else:
            p.add_argument("--manifest", required=True)
            p.add_argument("--clip_s", type=float, default=10.0)
            p.add_argument("--window_s", type=float, default=3.0)
            p.add_argument("--hop_s", type=float, default=1.5)
    a = ap.parse_args(argv)
    {"diarize": cmd_diarize, "tags": cmd_tags}[a.cmd](a)


if __name__ == "__main__":
    main()
