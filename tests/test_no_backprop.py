from __future__ import annotations

import numpy as np
import torch

from gar.core.agent import GAR1
from gar.core.config import load_config
from conftest import make_synthetic_warmup


def _walk_tensors(obj, seen=None):
    if seen is None:
        seen = set()
    oid = id(obj)
    if oid in seen:
        return
    seen.add(oid)
    if isinstance(obj, torch.Tensor):
        yield obj
        return
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _walk_tensors(v, seen)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _walk_tensors(v, seen)
    elif hasattr(obj, "__dict__"):
        for v in vars(obj).values():
            yield from _walk_tensors(v, seen)


def test_no_backprop_and_bounded_preallocated_memory(monkeypatch, device_name):
    def forbidden(*args, **kwargs):
        raise RuntimeError("backprop forbidden")

    monkeypatch.setattr(torch.Tensor, "backward", forbidden)
    monkeypatch.setattr(torch.autograd, "backward", forbidden)

    cfg = load_config()
    agent = GAR1(cfg, action_dim=4, device=device_name, seed=7)
    keys_ptr0 = agent.memory.keys.data_ptr()
    w_ptr0 = agent.model.W.data_ptr()
    k_next_ptr0 = agent.memory.k_next.data_ptr()

    warm = make_synthetic_warmup(2000, seed=99)
    agent.run_shared_warmup(warm)
    assert agent.lens_frozen
    assert agent.warm_records is None

    rng = np.random.default_rng(321)
    frame = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    for t in range(2500):
        a = agent.act(frame)
        nxt = np.clip(frame.astype(np.int32) + rng.integers(-25, 26, size=frame.shape), 0, 255).astype(np.uint8)
        term = (t % 150 == 149)
        trunc = (t % 500 == 499)
        agent.observe(float(rng.uniform(-1, 1)), nxt, term, trunc)
        if term or trunc:
            agent.end_episode()
        assert agent.memory.size <= 20000
        if t % 100 == 0:
            frame = nxt
        else:
            frame = nxt

    assert agent.memory.keys.data_ptr() == keys_ptr0
    assert agent.memory.k_next.data_ptr() == k_next_ptr0
    assert agent.model.W.data_ptr() == w_ptr0
    assert torch.isfinite(agent.model.W).all()
    assert torch.isfinite(agent.model.P).all()
    assert torch.isfinite(agent.model.A_lstd).all()
    assert torch.isfinite(agent.memory.Q[: agent.memory.size]).all()
    for t in _walk_tensors(agent):
        assert not t.requires_grad, f"Found requires_grad tensor of shape {tuple(t.shape)}"
