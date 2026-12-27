"""Seeding, hashing, provenance, and file logging utilities."""
from __future__ import annotations

import csv
import hashlib
import json
import random
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from gar.core.config import REPO_ROOT


def set_global_seeds(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed) % (2**32 - 1))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tensor_sha256(*tensors: torch.Tensor) -> str:
    h = hashlib.sha256()
    for t in tensors:
        arr = t.detach().cpu().contiguous().numpy()
        h.update(str(arr.shape).encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, stderr=subprocess.DEVNULL, text=True
        )
        return out.strip()
    except Exception:
        return "unknown"


def git_dirty() -> bool:
    try:
        out = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=REPO_ROOT, stderr=subprocess.DEVNULL, text=True,
        )
        return bool(out.strip())
    except Exception:
        return False


def write_yaml(path: str | Path, data: dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)


class JsonlWriter:
    def __init__(self, path: str | Path, append: bool = False):
        self.path = Path(path)
        self.f = open(self.path, "a" if append else "w", encoding="utf-8", buffering=1)

    def write(self, obj: dict[str, Any]) -> None:
        self.f.write(json.dumps(obj, default=_json_default) + "\n")

    def close(self) -> None:
        if not self.f.closed:
            self.f.close()


def _json_default(obj: Any):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, torch.Tensor):
        return obj.item() if obj.numel() == 1 else obj.detach().cpu().tolist()
    raise TypeError(f"Not JSON serializable: {type(obj)!r}")


class CsvWriter:
    def __init__(self, path: str | Path, fieldnames: list[str], append: bool = False):
        self.path = Path(path)
        exists_nonempty = self.path.exists() and self.path.stat().st_size > 0
        self.fieldnames = list(fieldnames)
        self.f = open(self.path, "a" if (append and exists_nonempty) else "w", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.f, fieldnames=self.fieldnames, extrasaction="ignore")
        if not (append and exists_nonempty):
            self.writer.writeheader()
            self.f.flush()

    def write(self, row: dict[str, Any]) -> None:
        clean = {k: _scalar(v) for k, v in row.items() if k in self.fieldnames}
        self.writer.writerow(clean)
        self.f.flush()

    def close(self) -> None:
        if not self.f.closed:
            self.f.close()


def _scalar(v: Any):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.bool_,)):
        return int(v)
    if isinstance(v, torch.Tensor):
        return v.item() if v.numel() == 1 else str(v.detach().cpu().tolist())
    return v
