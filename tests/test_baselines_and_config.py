from __future__ import annotations

import io

import numpy as np
import pytest
import torch

from baselines import CleanKNN_HC, MFEC, Random, RunRightPriorArgmax, RunRightPriorSample
from gar.core.agent import GAR1
from gar.core.config import load_config
from conftest import make_synthetic_warmup


def test_strict_config_and_variant_dimensions():
    with pytest.raises(ValueError):
        load_config({"memory": {"not_a_real_key": 1}})
    with pytest.raises(ValueError):
        load_config({"model": {"use_rulebook": False}})
    cfg_ctrl = load_config({"lens": {"use_ctrl_filters": True}})
    a = GAR1(cfg_ctrl, 4, device="cpu", seed=0)
    assert a.lens.n_filters == 24 and a.lens.d_z == 768
    cfg_rhythm = load_config({"lens": {"use_rhythm_traces": True}})
    ar = GAR1(cfg_rhythm, 4, device="cpu", seed=0)
    assert ar.lens.d_k == 512 + 512
    cfg_cyc = load_config({"lens": {"use_cycle_tags": True}})
    ac = GAR1(cfg_cyc, 4, device="cpu", seed=0)
    assert ac.lens.d_k == 512 + 12


@pytest.mark.slow
def test_shared_lens_hashes_and_baseline_api(device_name):
    warm = make_synthetic_warmup(2000, seed=555)
    cfg_g = load_config()
    g = GAR1(cfg_g, 4, device=device_name, seed=1)
    g.run_shared_warmup(warm)
    lhash = g.lens_sha256()

    cfg_ps = load_config({
        "model": {"use_rulebook": False},
        "policy": {"force_beta": 1.0},
        "referee": {"use_surprise_plasticity": False, "use_chapter_tags": False, "use_consolidation": False},
    })
    ps = GAR1(cfg_ps, 4, device=device_name, seed=2)
    ps.run_shared_warmup(warm)
    assert ps.lens_sha256() == lhash

    mf = MFEC(load_config(), 4, device=device_name, seed=3)
    mf.run_shared_warmup(warm)
    assert mf.lens_sha256() == lhash

    knn = CleanKNN_HC(load_config(), 4, device=device_name, seed=4)
    knn.run_shared_warmup(warm)
    assert knn.lens_sha256() == lhash

    rng = np.random.default_rng(8)
    f0 = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    f1 = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    for agent in (g, ps, mf, knn):
        a = agent.act(f0)
        agent.observe(0.25, f1, False, False)
        agent.end_episode()
        snap = agent.snapshot_for_eval()
        snap.eval_mode(True)
        buf = io.BytesIO()
        torch.save(snap.state_dict(), buf)
        buf.seek(0)
        sd = torch.load(buf, weights_only=True)
        snap2 = GAR1(agent.cfg, 4, device=device_name, seed=9) if agent.__class__ is GAR1 \
            else agent.__class__(agent.cfg, 4, device=device_name, seed=9)
        snap2.load_state_dict(sd)

    # Simple policies also expose full canonical interface and deterministic eval snapshots.
    for cls in (Random, RunRightPriorSample, RunRightPriorArgmax):
        b = cls(load_config(), 6, device="cpu", seed=0)
        acts = [b.act(f0) for _ in range(4)]
        assert all(0 <= x < 6 for x in acts)
        b.observe(0.0, f1, True, False)
        b.end_episode()
        s1, s2 = b.snapshot_for_eval(), b.snapshot_for_eval()
        seq1 = [s1.act(f0) for _ in range(20)]
        seq2 = [s2.act(f0) for _ in range(20)]
        assert seq1 == seq2
        if cls is RunRightPriorArgmax:
            assert set(seq1) == {4}
