"""Verify ProbeGAR1 is strictly non-invasive and refuses test seeds."""
import numpy as np
import torch

from gar.core.config import default_config
from experiments.calibrate import assert_validation_seeds
from experiments.diagnose_pong import ProbeGAR1, select_stream_perm
from experiments.calibrate import ValidationABASchedule
from gar.core.agent import GAR1


def _synthetic_warmup(n=2000, seed=42):
    rng = np.random.default_rng(seed)
    recs = []
    prev = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    for i in range(n):
        nxt = np.clip(prev.astype(np.int32) + rng.integers(-25, 26, size=prev.shape), 0, 255).astype(np.uint8)
        term = (i % 150 == 149)
        recs.append((prev, int(rng.integers(0, 4)), float(rng.uniform(-1, 1)), nxt, term, False))
        prev = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8) if term else nxt
    return recs


def test_probe_is_bit_identical_and_asserts_test_seed_refusal():
    for bad in ([0], [1, 2], [101, 4]):
        try:
            assert_validation_seeds(bad)
            raise AssertionError("Should have refused test seed")
        except ValueError:
            pass

    cfg = default_config()
    warm = _synthetic_warmup(2000, seed=42)
    a_plain = GAR1(cfg, action_dim=4, device="cpu", seed=7)
    a_probe = ProbeGAR1(cfg, action_dim=4, device="cpu", seed=7, max_steps=200, t1_step=2050)
    a_plain.run_shared_warmup(warm)
    a_probe.run_shared_warmup(warm)

    rng = np.random.default_rng(999)
    obs = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    for i in range(180):
        act1 = a_plain.act(obs)
        act2 = a_probe.act(obs)
        assert act1 == act2
        nxt = np.clip(obs.astype(np.int32) + rng.integers(-20, 21, size=obs.shape), 0, 255).astype(np.uint8)
        r = float(rng.uniform(-1, 1))
        term = bool(i % 60 == 59)
        a_plain.observe(r, nxt, term, False)
        a_probe.observe(r, nxt, term, False)
        assert torch.equal(a_plain.model.W, a_probe.model.W)
        assert torch.equal(a_plain.model.P, a_probe.model.P)
        assert torch.equal(a_plain.memory.Q, a_probe.memory.Q)
        assert a_plain.referee.mode == a_probe.referee.mode
        obs = nxt if not term else rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
        if term:
            a_plain.end_episode()
            a_probe.end_episode()


def test_select_stream_perm_stationary_never_swaps():
    vs = ValidationABASchedule(101)
    assert select_stream_perm("stationary", None, vs.t1 + 500, 4) == [0, 1, 2, 3]
    assert select_stream_perm("stationary", vs, vs.t1 + 500, 4) == [0, 1, 2, 3]
    assert select_stream_perm("val_aba", vs, vs.t1 - 1, 4) == [0, 1, 2, 3]
    assert select_stream_perm("val_aba", vs, vs.t1, 4) == [0, 1, 3, 2]
