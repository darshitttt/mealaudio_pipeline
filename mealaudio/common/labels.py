"""Episode labels csv:  audio_path,label[,start_s,end_s,group,subtype]   (label: meal | no_meal)."""
import csv
from typing import List


def is_meal(s: str) -> int:
    s = s.strip().lower().replace("-", "_").replace(" ", "_")
    assert s in ("meal", "1", "true", "no_meal", "nomeal", "not_meal", "0", "false"), f"unknown label '{s}' (use meal / no_meal)"
    return int(s in ("meal", "1", "true"))


def read_labels(path: str) -> List[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def segment_frames(row: dict, hop_s: float, n_total: int):
    """Frame range [fs, fe) of a labels row on a series with frame hop `hop_s` (blank start/end = whole file)."""
    fs = int(round(float(row.get("start_s") or 0) / hop_s))
    fe = int(round(float(row["end_s"]) / hop_s)) if row.get("end_s") else n_total
    return fs, fe
