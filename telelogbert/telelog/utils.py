"""Config loading, seeding, paths, JSON helpers, logging."""
from __future__ import annotations

import argparse
import copy
import json
import logging
import random
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------------------- config
def deep_update(base: dict, upd: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def _load_yaml(path: Path) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    parent = cfg.pop("inherit", None)
    if parent:
        cfg = deep_update(_load_yaml(path.parent / parent), cfg)
    return cfg


def load_config(path, overrides=()) -> dict:
    """Load a YAML config (supports `inherit:`) and apply `a.b=value` overrides."""
    path = Path(path)
    if not path.is_absolute():
        path = (Path.cwd() / path) if (Path.cwd() / path).exists() else PROJECT_ROOT / path
    cfg = _load_yaml(path)
    for ov in overrides or ():
        key, val = ov.split("=", 1)
        d = cfg
        ks = key.split(".")
        for k in ks[:-1]:
            d = d.setdefault(k, {})
        d[ks[-1]] = yaml.safe_load(val)
    return cfg


def add_common_args(ap: argparse.ArgumentParser) -> argparse.ArgumentParser:
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="override config values, e.g. --set finetune.epochs=2 data.n_train=500")
    return ap


def get_paths(cfg: dict) -> dict:
    root = PROJECT_ROOT
    data = root / cfg["paths"]["data_dir"]
    out = root / cfg["paths"]["output_dir"]
    p = {
        "data": data,
        "raw": data / "raw",
        "processed": data / "processed",
        "pretrain": data / "pretrain",
        "loghub": data / "loghub",
        "outputs": out,
        "runs": out / "runs",
        "pretrained": out / "pretrained",
        "results": out / "results",
    }
    for v in p.values():
        v.mkdir(parents=True, exist_ok=True)
    return p


# ----------------------------------------------------------------------------- misc
def set_seed(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_device():
    import torch
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def read_jsonl(path) -> list:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, records) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def save_json(path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)

    def _default(o):
        try:
            import numpy as np
            if isinstance(o, np.generic):
                return o.item()
            if isinstance(o, np.ndarray):
                return o.tolist()
        except ImportError:
            pass
        return str(o)

    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_default)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def get_logger(name: str = "telelog", log_file=None) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S")
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(fmt)
        logger.addHandler(h)
    if log_file:
        fh = logging.FileHandler(log_file)
        fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
        logger.addHandler(fh)
    return logger
