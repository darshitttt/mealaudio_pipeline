"""Small file helpers shared by every stage (torch-free)."""
import hashlib
import json
import os
from typing import Iterable, List


def read_jsonl(path: str) -> List[dict]:
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path: str, records: Iterable[dict]):
    with open(path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def load_json(path: str):
    with open(path) as f:
        return json.load(f)


def file_id(path: str) -> str:
    """Stable cache name of an audio file (series .npy, level-baseline .rms.npy)."""
    return hashlib.sha1(os.path.abspath(path).encode()).hexdigest()[:16]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()
