from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def pytest_configure(config):
    config.addinivalue_line("markers", "mario: tests requiring the Python 3.13 Mario worker venv")
    config.addinivalue_line("markers", "slow: multi-agent warm-up integration tests")


@pytest.fixture(scope="session")
def device_name() -> str:
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def make_synthetic_warmup(n: int = 2000, seed: int = 123, episode_len: int = 170) -> list:
    rng = np.random.default_rng(seed)
    records = []
    prev = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    for i in range(n):
        if i > 0 and i % episode_len == 0:
            prev = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
        # Temporally correlated but noisy pixel stream with episode resets.
        nxt = np.clip(prev.astype(np.int32) + rng.integers(-30, 31, size=prev.shape), 0, 255).astype(np.uint8)
        a = int(rng.integers(0, 4))
        r = float(rng.uniform(-1.0, 1.0))
        term = bool(i % episode_len == episode_len - 1)
        trunc = False
        records.append((prev, a, r, nxt, term, trunc))
        prev = nxt
    return records
