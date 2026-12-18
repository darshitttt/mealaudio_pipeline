"""Self-contained frame-based DER (NIST-style, 10 ms grid, optimal speaker mapping, optional collar).

Segments are lists of (start_s, end_s, speaker). Overlapping reference speech is scored; hypotheses here
are single-label so overlap shows up as missed speech (set skip_overlap=True to ignore overlapped frames).
"""
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

Seg = Tuple[float, float, str]
FR = 0.01


def to_matrix(segs: List[Seg], n_frames: int, spk_index: Dict[str, int]) -> np.ndarray:
    M = np.zeros((len(spk_index), n_frames), dtype=bool)
    for s, e, spk in segs:
        M[spk_index[spk], max(0, int(round(s / FR))): min(n_frames, int(round(e / FR)))] = True
    return M


def der(ref: List[Seg], hyp: List[Seg], collar: float = 0.25, skip_overlap: bool = False, uem=None) -> Dict[str, float]:
    if not ref:
        return {"DER": float("nan"), "miss": 0, "fa": 0, "conf": 0, "total": 0}
    T = max(max(e for _, e, _ in ref), max((e for _, e, _ in hyp), default=0.0))
    n = int(np.ceil(T / FR)) + 1
    rs = {s: i for i, s in enumerate(sorted({x[2] for x in ref}))}
    hs = {s: i for i, s in enumerate(sorted({x[2] for x in hyp}))}
    R, H = to_matrix(ref, n, rs), to_matrix(hyp, n, hs) if hs else np.zeros((0, n), bool)

    valid = np.ones(n, bool)
    if uem is not None:
        valid[:] = False
        valid[int(uem[0] / FR): int(uem[1] / FR)] = True
    if collar > 0:  # ignore +-collar around every reference boundary
        c = int(round(collar / FR))
        for s, e, _ in ref:
            for b in (int(round(s / FR)), int(round(e / FR))):
                valid[max(0, b - c): b + c] = False
    nref, nhyp = R.sum(0), (H.sum(0) if len(H) else np.zeros(n, int))
    if skip_overlap:
        valid &= nref <= 1
        valid &= nhyp <= 1

    # optimal one-to-one mapping maximising co-occurrence time on valid frames
    if len(H):
        C = (R[:, None, :] & H[None, :, :] & valid[None, None, :]).sum(-1)
        ri, hi = linear_sum_assignment(-C)
        ncorrect = np.zeros(n, int)
        for r_, h_ in zip(ri, hi):
            ncorrect += (R[r_] & H[h_]).astype(int)
    else:
        ncorrect = np.zeros(n, int)
    miss = np.maximum(nref - nhyp, 0)
    fa = np.maximum(nhyp - nref, 0)
    conf = np.minimum(nref, nhyp) - ncorrect
    tot = nref[valid].sum()
    if tot == 0:
        return {"DER": float("nan"), "miss": 0, "fa": 0, "conf": 0, "total": 0}
    d = {"miss": miss[valid].sum() / tot, "fa": fa[valid].sum() / tot, "conf": conf[valid].sum() / tot}
    d["DER"] = d["miss"] + d["fa"] + d["conf"]
    d["total"] = float(tot * FR)
    return {k: float(v) for k, v in d.items()}


if __name__ == "__main__":
    ref = [(0, 5, "A"), (5, 10, "B"), (10, 15, "A")]
    assert der(ref, [(0, 5, "x"), (5, 10, "y"), (10, 15, "x")], collar=0)["DER"] < 1e-6
    d = der(ref, [(0, 5, "x"), (5, 10, "x"), (10, 15, "x")], collar=0)
    assert abs(d["conf"] - 1 / 3) < 1e-3, d
    print("der ok", d)
