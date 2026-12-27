from __future__ import annotations

import hashlib
import io
import json

import numpy as np
import torch

from gar.core.agent import GAR1
from gar.core.config import load_config
from conftest import make_synthetic_warmup


def _update_hash(h, obj):
    if isinstance(obj, torch.Tensor):
        arr = obj.detach().cpu().contiguous().numpy()
        h.update(b"TENSOR")
        h.update(str(arr.shape).encode())
        h.update(str(arr.dtype).encode())
        h.update(arr.tobytes())
    elif isinstance(obj, dict):
        h.update(b"DICT")
        for k in sorted(obj.keys(), key=str):
            h.update(str(k).encode())
            _update_hash(h, obj[k])
    elif isinstance(obj, (list, tuple)):
        h.update(b"SEQ")
        for v in obj:
            _update_hash(h, v)
    else:
        h.update(json.dumps(obj, sort_keys=True, default=str).encode())


def full_state_hash(agent: GAR1) -> str:
    h = hashlib.sha256()
    _update_hash(h, agent.state_dict())
    return h.hexdigest()


def _lens_hash(agent: GAR1) -> str:
    h = hashlib.sha256()
    for t in (agent.lens.F, agent.lens.mu_f, agent.lens.sigma_f):
        _update_hash(h, t)
    return h.hexdigest()


def test_eval_purity_and_state_dict_roundtrip(device_name):
    cfg = load_config()
    agent = GAR1(cfg, action_dim=4, device=device_name, seed=42)
    agent.run_shared_warmup(make_synthetic_warmup(2000, seed=77))

    rng = np.random.default_rng(123)
    frame = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    for t in range(3000):
        a = agent.act(frame)
        nxt = np.clip(frame.astype(np.int32) + rng.integers(-20, 21, size=frame.shape), 0, 255).astype(np.uint8)
        agent.observe(float(rng.normal()), nxt, t % 137 == 136, False)
        frame = nxt

    hash_before = full_state_hash(agent)
    lens_hash_before = _lens_hash(agent)

    snap = agent.snapshot_for_eval()
    snap_books_hash_before = full_state_hash(snap)
    srng = np.random.default_rng(999)
    eframe = srng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    for t in range(1000):
        ea = snap.act(eframe)
        enext = np.clip(eframe.astype(np.int32) + srng.integers(-15, 16, size=eframe.shape), 0, 255).astype(np.uint8)
        snap.observe(0.0, enext, terminated=(t % 100 == 99), truncated=False)
        if t % 100 == 99:
            snap.end_episode()
        eframe = enext

    # 1. Training agent is bit-identical after evaluation on snapshot.
    assert full_state_hash(agent) == hash_before
    # 2. Snapshot itself does zero learning (books, Q, referee, noise EMAs unchanged).
    # Exclude short-term traces and pending/act RNG from comparison by comparing model+memory+Q.
    assert torch.equal(snap.model.W, agent.model.W)
    assert torch.equal(snap.model.theta_V, agent.model.theta_V)
    assert torch.equal(snap.memory.Q, agent.memory.Q)
    assert int(snap.memory.size) == int(agent.memory.size)
    assert snap.referee.noise2 == agent.referee.noise2
    assert _lens_hash(agent) == lens_hash_before

    # 3. state_dict torch.save / torch.load(weights_only=True) round-trip.
    buf = io.BytesIO()
    torch.save(agent.state_dict(), buf)
    buf.seek(0)
    loaded_sd = torch.load(buf, weights_only=True)
    clone = GAR1(load_config(), action_dim=4, device=device_name, seed=42)
    clone.load_state_dict(loaded_sd)
    probe = srng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    a_orig = agent.act(probe)
    a_clone = clone.act(probe)
    assert a_orig == a_clone

    # 4. Continue 5,000 online learning steps on training agent -> lens stays bit-identical.
    agent.observe(0.1, probe, False, False)
    clone.observe(0.1, probe, False, False)
    frame = probe
    for t in range(5000):
        a = agent.act(frame)
        nxt = np.clip(frame.astype(np.int32) + rng.integers(-20, 21, size=frame.shape), 0, 255).astype(np.uint8)
        agent.observe(float(rng.normal()), nxt, t % 211 == 210, False)
        frame = nxt
    assert _lens_hash(agent) == lens_hash_before
