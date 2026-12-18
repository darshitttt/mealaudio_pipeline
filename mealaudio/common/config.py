"""Tiny YAML config helpers + reproducibility utils."""
import os
import random
from typing import Any, Dict

import numpy as np
import yaml


def load_config(path: str, overrides: Dict[str, Any] = None) -> Dict[str, Any]:
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    for k, v in (overrides or {}).items():
        d = cfg
        parts = k.split(".")
        for p in parts[:-1]:
            d = d.setdefault(p, {})
        d[parts[-1]] = v
    return cfg


def parse_overrides(items):
    """['a.b=3', 'x=foo'] -> {'a.b': 3, 'x': 'foo'} (values parsed with yaml)."""
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        out[k] = yaml.safe_load(v)
    return out


def seed_everything(seed: int = 0):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def worker_init_fn(worker_id: int):
    """DataLoader workers: give numpy a distinct seed per worker (python `random` / torch are seeded by PyTorch)."""
    import torch
    np.random.seed((torch.initial_seed() + worker_id) % (2 ** 32))
