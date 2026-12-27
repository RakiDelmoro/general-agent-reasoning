from __future__ import annotations

import hashlib

import numpy as np
import torch

from gar.core.agent import GAR1
from gar.core.config import load_config
from gar.core.referee import Referee, STEADY, SURPRISE
from conftest import make_synthetic_warmup


def _tensor_hash(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def test_pre_update_prediction_and_w_before_unchanged_at_rls_call(device_name):
    cfg = load_config()
    agent = GAR1(cfg, action_dim=4, device=device_name, seed=3)
    agent.run_shared_warmup(make_synthetic_warmup(2000, seed=11))

    orig_rls = agent.model.rls_update
    seen = {}

    def spy_rls(a, z, z_next, r, lam):
        seen["w_hash_at_rls"] = _tensor_hash(agent.model.W)
        seen["z_pred_from_w_at_rls"] = (agent.model.make_phi(z) @ agent.model.W[int(a)])[: agent.lens.d_z].clone()
        return orig_rls(a, z, z_next, r, lam)

    agent.model.rls_update = spy_rls
    rng = np.random.default_rng(5)
    f0 = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    f1 = np.clip(f0.astype(np.int32) + 40, 0, 255).astype(np.uint8)
    w_before = _tensor_hash(agent.model.W)
    mem_q_before = _tensor_hash(agent.memory.Q)
    a = agent.act(f0)
    # act() itself must not mutate W or Q.
    assert _tensor_hash(agent.model.W) == w_before
    assert _tensor_hash(agent.memory.Q) == mem_q_before
    z_pred_pending = agent.pending["z_pred_hat"].clone()
    z_t_saved = agent.pending["z_t"].clone()
    expected_at_act = agent.model.make_phi(z_t_saved) @ agent.model.W[a]
    assert torch.allclose(z_pred_pending, expected_at_act[: agent.lens.d_z], atol=1e-6)

    agent.observe(0.5, f1, False, False)
    assert seen["w_hash_at_rls"] == w_before
    assert torch.allclose(seen["z_pred_from_w_at_rls"], z_pred_pending, atol=1e-6)
    assert _tensor_hash(agent.model.W) != w_before
    z_pred_after = (agent.model.make_phi(z_t_saved) @ agent.model.W[a])[: agent.lens.d_z]
    assert not torch.allclose(z_pred_after, z_pred_pending, atol=1e-5)


def _confident_input(e_sq, step):
    # Small lev relative to EMA_lev=1.0 makes conf_rb ~ 1 (confident), small d1 also conf_mem high.
    return {"e_sq": e_sq, "lev_t": 0.1, "d1_t": 0.001, "decision_step": step}


def _novel_input(e_sq, step):
    # Huge d1 and lev -> conf_mem ~ 0 and conf_rb << 0.5 (low confidence novelty).
    return {"e_sq": e_sq, "lev_t": 1e4, "d1_t": 100.0, "decision_step": step}


def test_novelty_vs_true_surprise_and_gate_switch():
    cfg = load_config()
    rcfg = dict(cfg["referee"])
    rcfg["grace_steps_after_warmup"] = 0

    ref_gated = Referee(rcfg, cfg["model"], cfg["memory"])
    ref_gated.initialize(noise2=1e-3, ema_lev=1.0, decision_step=0)
    last = None
    for s in range(50):
        last = ref_gated.step(_novel_input(0.05, s))
    assert last["mode"] == STEADY
    assert ref_gated.chapter == 0
    assert last["exploring_new_flag"] is True

    rcfg_ungated = dict(rcfg)
    rcfg_ungated["confidence_gate_in_referee"] = False
    ref_ungated = Referee(rcfg_ungated, cfg["model"], cfg["memory"])
    ref_ungated.initialize(noise2=1e-3, ema_lev=1.0, decision_step=0)
    opened = False
    for s in range(50):
        out = ref_ungated.step(_novel_input(0.05, s))
        opened = opened or out["surprise_opened"]
    assert opened and ref_ungated.mode == SURPRISE


def test_chapter_once_and_cooldown_and_hysteresis():
    cfg = load_config()
    rcfg = dict(cfg["referee"])
    rcfg["use_chapter_tags"] = True
    rcfg["grace_steps_after_warmup"] = 0
    rcfg["h_seg"] = 25
    rcfg["chapter_cooldown"] = 50
    rcfg["h_on"] = 5
    rcfg["h_off"] = 10

    ref = Referee(rcfg, cfg["model"], cfg["memory"])
    ref.initialize(noise2=1e-4, ema_lev=1.0, decision_step=0)
    for s in range(500):
        ref.noise2 = 1e-4  # hold calibrated noise fixed to isolate counter logic
        out = ref.step(_confident_input(0.01, s))  # s_t ~ 100 -> s_fast ~ 100
    assert ref.mode == SURPRISE
    assert ref.chapter == 1, f"Expected exactly one chapter tag, got {ref.chapter}"

    # Close quickly (fewer than chapter cooldown steps since first tag? 500 steps already exceeded cooldown;
    # force steps_since_last_chapter small to test cooldown explicitly).
    ref.steps_since_last_chapter = 0
    rcfg_close = 1e9
    old_close = ref.close_thresh
    ref.close_thresh = rcfg_close
    for s in range(rcfg["h_off"]):
        out = ref.step(_confident_input(0.0, 500 + s))
    assert ref.mode == STEADY
    ref.close_thresh = old_close

    # Reopen inside cooldown (takes h_on steps) and run well past h_seg but stay within cooldown.
    for s in range(30):
        ref.noise2 = 1e-4
        ref.step(_confident_input(0.01, 520 + s))
    assert ref.mode == SURPRISE
    assert ref.chapter == 1, "Second chapter must not open during cooldown"

    # Hysteresis on a fresh referee: drop s_fast below close_thresh for h_off-1 steps -> stays open.
    ref2 = Referee(rcfg, cfg["model"], cfg["memory"])
    ref2.initialize(noise2=1e-4, ema_lev=1.0, decision_step=0)
    for s in range(10):
        ref2.noise2 = 1e-4
        ref2.step(_confident_input(0.01, s))
    assert ref2.mode == SURPRISE
    ref2.close_thresh = 1e9  # force s_fast < close_thresh counter branch each step
    for s in range(rcfg["h_off"] - 1):
        ref2.step({"e_sq": 0.0, "lev_t": 0.1, "d1_t": 0.0, "decision_step": 100 + s})
        assert ref2.mode == SURPRISE
    ref2.step({"e_sq": 0.0, "lev_t": 0.1, "d1_t": 0.0, "decision_step": 200})
    assert ref2.mode == STEADY
