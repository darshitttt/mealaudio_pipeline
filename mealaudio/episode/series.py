"""Reading a series folder written by extract_series (index.csv + series_meta.json + <id>.npy)."""
import csv
import json
import os
import warnings
from typing import Dict, Optional

from ..common.io import sha256_file


def series_index(series_dir: str) -> Dict[str, str]:
    """{audio_path: npy path}. npy paths are resolved inside series_dir, so a moved series folder keeps working."""
    out = {}
    with open(os.path.join(series_dir, "index.csv"), newline="") as f:
        for r in csv.DictReader(f):
            p = r["npy"]
            if not os.path.exists(p):
                p = os.path.join(series_dir, os.path.basename(p))
            out[r["audio_path"]] = p
    return out


def check_series(series_dir: str, cfg: dict, export_dir: Optional[str] = None) -> dict:
    """Series must come from the graph described by deploy_config (same classes; same file if export_dir is given)."""
    meta = json.load(open(os.path.join(series_dir, "series_meta.json")))
    assert meta["classes"] == cfg["tag_classes"], "series were extracted with a different class list than --export_dir"
    if export_dir:
        p = os.path.join(export_dir, f"tags_{meta.get('precision', 'fp32')}.onnx")
        if os.path.exists(p) and meta.get("tag_model_sha256") and sha256_file(p) != meta["tag_model_sha256"]:
            warnings.warn(f"{series_dir} was extracted with a different {os.path.basename(p)} than the one in {export_dir} "
                          "(re-export since?): re-run extract_series into a new folder", stacklevel=2)
    return meta
