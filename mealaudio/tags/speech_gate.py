"""Speech tag as VAD: window-level P/R on RTTM-annotated sessions, recall-targeted threshold.
python -m mealaudio.tags.speech_gate --tag_ckpt runs/tags_mn10/best.pt \
   --sessions data/speaker/dipco/sessions.csv data/speaker/notsofar/sessions.csv \
   --tune_split dev --eval_split eval --recall 0.95 [--max_s 900]
"""
import argparse, json, os
import numpy as np, torch, torch.nn.functional as F
from sklearn.metrics import average_precision_score, precision_recall_curve
from ..common.audio import load_audio
from ..speaker.data import read_rttm, read_sessions_csv
from .evaluate import load_tag_model


@torch.no_grad()
def session_probs(m, row, sidx, dev, win_s, hop_s, max_s, batch=64):
    sr = m.backbone.sr
    wav = load_audio(row["audio_path"], sr, 0.0, max_s)
    w, h = int(win_s * sr), int(hop_s * sr)
    if wav.numel() < w:
        wav = F.pad(wav, (0, w - wav.numel()))
    starts = np.arange(0, wav.numel() - w + 1, h)
    P = []
    for i in range(0, len(starts), batch):
        x = torch.stack([wav[s:s + w] for s in starts[i:i + batch]]).to(dev)
        P.append(torch.sigmoid(m(x)[0][:, sidx].float()).cpu())
    mask = np.zeros(int(wav.numel() / sr * 100) + 200, bool)
    for s, e, _ in read_rttm(row["rttm_path"]):
        mask[int(s * 100): int(np.ceil(e * 100))] = True
    y = np.array([mask[int(t * 100): int((t + win_s) * 100)].mean() >= 0.5 for t in starts / sr])
    return torch.cat(P).numpy(), y


def collect(m, rows, sidx, dev, a):
    P, Y = zip(*[session_probs(m, r, sidx, dev, a.win_s, a.hop_s, a.max_s) for r in rows])
    return np.concatenate(P), np.concatenate(Y)


def pr_at(p, y, thr):
    pred = p >= thr
    tp = (pred & y).sum()
    P, R = tp / max(pred.sum(), 1), tp / max(y.sum(), 1)
    return {"precision": float(P), "recall": float(R), "F1": float(2 * P * R / max(P + R, 1e-9)),
            "pos_rate": float(y.mean()), "AP": float(average_precision_score(y, p))}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag_ckpt", required=True)
    ap.add_argument("--sessions", nargs="+", required=True)
    ap.add_argument("--tune_split", required=True)
    ap.add_argument("--eval_split", required=True)
    ap.add_argument("--recall", type=float, default=0.95)
    ap.add_argument("--win_s", type=float, default=1.5)
    ap.add_argument("--hop_s", type=float, default=0.75)
    ap.add_argument("--max_s", type=float, default=None)
    a = ap.parse_args(argv)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = load_tag_model(a.tag_ckpt, dev)
    sidx = m.class_names.index("Speech")
    rows = [r for p in a.sessions for r in read_sessions_csv(p)]
    p, y = collect(m, [r for r in rows if r["split"] == a.tune_split], sidx, dev, a)
    pr, rc, th = precision_recall_curve(y, p)
    ok = np.where(rc[:-1] >= a.recall)[0]
    thr = float(th[ok[-1]]) if len(ok) else 0.0      # highest threshold that still reaches the recall target
    print(f"tune/{a.tune_split}: threshold={thr:.4f}", pr_at(p, y, thr))
    pe, ye = collect(m, [r for r in rows if r["split"] == a.eval_split], sidx, dev, a)
    print(f"eval/{a.eval_split}:", pr_at(pe, ye, thr))
    print("eval @ default 0.5:", pr_at(pe, ye, 0.5))
    json.dump({"threshold": thr, "recall_target": a.recall},
              open(os.path.join(os.path.dirname(a.tag_ckpt), "speech_gate.json"), "w"))


if __name__ == "__main__":
    main()