"""Joint inference (tag head + speaker branch share ONE backbone pass per window) + clustering + DER evaluation.

  python -m mealaudio.speaker.diarize --spk_ckpt runs/speaker_mn10/last.pt --tag_ckpt runs/tags_mn10/best.pt \
      --sessions data/speaker/dipco/sessions.csv --tune_split dev --eval_split eval --vad tag
  (--vad oracle uses the reference speech regions: isolates the quality of embeddings + clustering.)
"""
import argparse
import json
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import AgglomerativeClustering

from ..common.audio import load_audio
from ..common.backbone import Backbone
from .data import read_rttm, read_sessions_csv
from .der import der
from .model import SpeakerBranch


class JointRunner:
    def __init__(self, spk_ckpt: str, tag_ckpt: Optional[str] = None, device: str = None):
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ck = torch.load(spk_ckpt, map_location="cpu")
        M = ck["model"]
        self.sr = M["sr"]
        self.backbone = Backbone(M["backbone"], sr=M["sr"], n_mels=M["n_mels"]).to(self.dev)
        dims = {int(k): v for k, v in ck["tap_dims"].items()}
        self.tap_ids = sorted(dims)
        self.branch = SpeakerBranch(dims, M["n_mels"], M["c"], M["tap_c"], M["emb"]).to(self.dev).eval()
        self.branch.load_state_dict(ck["branch"])
        self.head = None
        if tag_ckpt:
            from ..tags.evaluate import load_tag_model
            tm = load_tag_model(tag_ckpt, self.dev)
            assert tm.backbone.name == self.backbone.name, "tag and speaker models must share the same backbone"
            self.head = tm.head.eval()
            names = tm.class_names
            self.speech_idx = names.index("Speech")
            self.speech_thr = float(tm.thresholds[self.speech_idx])
        else:
            self.speech_idx, self.speech_thr = None, None

    @torch.no_grad()
    def run_windows(self, wav: torch.Tensor, win_s: float = 1.5, hop_s: float = 0.75, batch: int = 64):
        w, h = int(win_s * self.sr), int(hop_s * self.sr)
        if wav.numel() < w:
            wav = F.pad(wav, (0, w - wav.numel()))
        starts = np.arange(0, wav.numel() - w + 1, h)
        embs, probs = [], []
        taps = sorted(set(self.tap_ids) | ({len(self.backbone.features) - 1} if self.head is not None else set()))
        for i in range(0, len(starts), batch):
            x = torch.stack([wav[s:s + w] for s in starts[i:i + batch]]).to(self.dev)
            o = self.backbone(x, taps=taps, return_mel=True)
            embs.append(self.branch(o["mel"], {k: o["maps"][k] for k in self.tap_ids}).float().cpu())
            if self.head is not None:
                probs.append(torch.sigmoid(self.head(o["final"])[0][:, self.speech_idx]).float().cpu())
        return {"starts": starts / self.sr, "emb": torch.cat(embs).numpy(),
                "speech_prob": torch.cat(probs).numpy() if probs else None, "win_s": win_s, "hop_s": hop_s}


# ------------------------------------------------------------------ clustering
def online_cluster(E: np.ndarray, thr: float) -> np.ndarray:
    """Leader-follower with running centroids (what you would run on-device, causally). thr = max cosine distance."""
    cents, counts, lab = [], [], []
    for e in E:
        if cents:
            d = [1 - float(c @ e) / (np.linalg.norm(c) + 1e-9) for c in cents]
            j = int(np.argmin(d))
            if d[j] <= thr:
                cents[j] = cents[j] * counts[j] + e
                counts[j] += 1
                cents[j] /= counts[j]
                lab.append(j)
                continue
        cents.append(e.copy()); counts.append(1); lab.append(len(cents) - 1)
    return np.array(lab)


def estimate_k(E, max_k=8):
    A = np.clip(E @ E.T, 0, None); np.fill_diagonal(A, 0)
    d = A.sum(1) + 1e-9
    L = np.eye(len(E)) - A / np.sqrt(d[:, None] * d[None, :])
    w = np.sort(np.linalg.eigvalsh(L))[: max_k + 1]
    return 2 + int(np.argmax(np.diff(w)[1:max_k]))      # largest eigengap, at least 2 speakers

def merge_small(E, lab, min_frac=0.05):
    ids, cnt = np.unique(lab, return_counts=True)
    big = ids[cnt >= min_frac * len(lab)]
    if len(big) == 0:
        big = ids[[cnt.argmax()]]
    if len(big) == len(ids):
        return lab
    C = np.stack([E[lab == b].mean(0) for b in big])
    C /= np.linalg.norm(C, axis=1, keepdims=True)
    small = ~np.isin(lab, big)
    lab = lab.copy()
    lab[small] = big[(E[small] @ C.T).argmax(1)]
    return lab

def cluster(E: np.ndarray, thr: float, n_spk: Optional[int] = None, method: str = "agglomerative") -> np.ndarray:
    if len(E) < 2:
        return np.zeros(len(E), int)
    E = E -E.mean(0, keepdims=True)
    E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
    if method == "eigengap" and not n_spk:
        n_spk, method = min(estimate_k(E), len(E)), "agglomerative"
    if method == "online":
        return online_cluster(E, thr)
    kw = {"n_clusters": n_spk} if n_spk else {"n_clusters": None, "distance_threshold": thr}
    lab = AgglomerativeClustering(metric="cosine", linkage="average", **kw).fit_predict(E)
    return lab if n_spk else merge_small(E, lab, 0.05)


def _mask_from_segs(segs, n_frames):
    m = np.zeros(n_frames, bool)
    for s, e, _ in segs:
        m[int(s * 100): int(np.ceil(e * 100))] = True
    return m


def decode(res: Dict, labels: np.ndarray, keep: np.ndarray, dur_s: float, speech_mask: Optional[np.ndarray] = None):
    """Each kept window owns its central `hop` seconds; adjacent windows with the same label are merged."""
    win, hop = res["win_s"], res["hop_s"]
    segs = []
    for s, l in zip(res["starts"][keep], labels):
        a = s + (win - hop) / 2
        b = a + hop
        if segs and segs[-1][2] == f"spk{l}" and abs(segs[-1][1] - a) < 1e-6:
            segs[-1] = (segs[-1][0], b, segs[-1][2])
        else:
            segs.append((a, b, f"spk{l}"))
    if speech_mask is not None:   # clip to known speech (oracle-VAD runs)
        out = []
        for a, b, l in segs:
            m = speech_mask[int(a * 100): int(b * 100)]
            d = np.diff(np.concatenate([[0], m.astype(np.int8), [0]]))
            for st, en in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
                out.append((a + st / 100, a + en / 100, l))
        segs = out
    return segs


def prepare_session(runner: JointRunner, row: dict, max_s: Optional[float], win_s: float, hop_s: float):
    wav = load_audio(row["audio_path"], runner.sr, 0.0, max_s)
    ref = [s for s in read_rttm(row["rttm_path"]) if max_s is None or s[0] < max_s]
    if max_s:
        ref = [(s, min(e, max_s), k) for s, e, k in ref]
    res = runner.run_windows(wav, win_s, hop_s)
    return {"res": res, "ref": ref, "dur": wav.numel() / runner.sr, "row": row}


def gate(sess: dict, vad: str, runner: JointRunner, min_speech_frac: float = 0.5, speech_thr: Optional[float] = None):
    res = sess["res"]
    n = int(sess["dur"] * 100) + 200
    if vad == "oracle":
        mask = _mask_from_segs(sess["ref"], n)
        frac = np.array([mask[int(s * 100): int((s + res["win_s"]) * 100)].mean() for s in res["starts"]])
        return frac >= min_speech_frac, mask
    if res["speech_prob"] is None:
        raise ValueError("--vad tag needs --tag_ckpt")
    return res["speech_prob"] >= (speech_thr if speech_thr is not None else runner.speech_thr), None


def score(sess, runner, thr, vad="oracle", n_spk_oracle=False, method="agglomerative", **gk):
    keep, mask = gate(sess, vad, runner, **gk)
    E = sess["res"]["emb"][keep]
    n_spk = len({s for _, _, s in sess["ref"]}) if n_spk_oracle else None
    lab = cluster(E, thr, n_spk, method) if len(E) else np.array([], int)
    hyp = decode(sess["res"], lab, keep, sess["dur"], mask)
    a = der(sess["ref"], hyp, collar=0.25)
    b = der(sess["ref"], hyp, collar=0.25, skip_overlap=True)
    return a, b, len(set(lab.tolist()))


def aggregate(results: List[Dict]) -> Dict[str, float]:
    tot = sum(r["total"] for r in results if r["total"] > 0)
    return {k: sum(r[k] * r["total"] for r in results if r["total"] > 0) / tot for k in ("DER", "miss", "fa", "conf")}


def evaluate(sessions: List[dict], runner: JointRunner, thresholds, vad, method="agglomerative", **gk):
    table = {}
    for t in thresholds:
        r_all, r_so = zip(*[score(s, runner, t, vad, False, method, **gk)[:2] for s in sessions])
        table[t] = {"DER": aggregate(list(r_all)), "DER_skip_overlap": aggregate(list(r_so))}
    oracle_k = [score(s, runner, 0.0, vad, True, method, **gk) for s in sessions]
    table["oracle_num_speakers"] = {"DER": aggregate([x[0] for x in oracle_k]),
                                    "DER_skip_overlap": aggregate([x[1] for x in oracle_k])}
    return table


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--spk_ckpt", required=True)
    ap.add_argument("--tag_ckpt", default=None)
    ap.add_argument("--sessions", required=True, nargs="+", help="one or more sessions.csv")
    ap.add_argument("--tune_split", default=None)
    ap.add_argument("--tune_groups", nargs="*", default=None, help="group ids held out from training (preferred)")
    ap.add_argument("--eval_split", required=True)
    ap.add_argument("--vad", choices=["oracle", "tag"], default="oracle")
    ap.add_argument("--method", choices=["agglomerative", "online", "eigengap"], default="agglomerative")
    ap.add_argument("--win_s", type=float, default=1.5)
    ap.add_argument("--hop_s", type=float, default=0.75)
    ap.add_argument("--max_s", type=float, default=None, help="only the first N seconds of each session (quick checks)")
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ap.add_argument("--out", default=None)
    ap.add_argument("--speech_thr", type=float, default=None, help="Speech-gate threshold (from speech_gate.json)")
    a = ap.parse_args(argv)

    runner = JointRunner(a.spk_ckpt, a.tag_ckpt)
    rows = [r for p in a.sessions for r in read_sessions_csv(p)]
    prep = lambda rs: [prepare_session(runner, r, a.max_s, a.win_s, a.hop_s) for r in rs]
    best_thr = a.thresholds[len(a.thresholds) // 2]
    result = {}
    tune_rows = [r for r in rows if (a.tune_groups and r["group_id"] in a.tune_groups) or
                 (not a.tune_groups and a.tune_split and r["split"] == a.tune_split)]
    if tune_rows:
        tab = evaluate(prep(tune_rows), runner, a.thresholds, a.vad, a.method, speech_thr=a.speech_thr)
        best_thr = min(a.thresholds, key=lambda t: tab[t]["DER"]["DER"])
        result["tune"] = {str(k): v for k, v in tab.items()}
        print(f"tuned threshold on {len(tune_rows)} sessions: {best_thr} (DER {tab[best_thr]['DER']['DER']:.3f})")
    ev_rows = [r for r in rows if r["split"] == a.eval_split]
    tab = evaluate(prep(ev_rows), runner, [best_thr], a.vad, a.method, speech_thr=a.speech_thr)
    result["eval"] = {str(k): v for k, v in tab.items()}
    result["threshold"] = best_thr
    print(json.dumps(result["eval"], indent=1))
    if a.out:
        json.dump(result, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
