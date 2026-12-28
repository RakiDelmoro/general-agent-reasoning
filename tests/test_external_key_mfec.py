"""Tests for ExternalKeyMFEC (golden equivalence, eval purity, key norm, C_8x8 shared lens)."""
from __future__ import annotations

import io

import numpy as np
import torch

from baselines.mfec import MFEC
from gar.core.config import load_config
from perception.external_key_mfec import ExternalKeyMFEC, StockMFECFastQ


def test_stock_fast_q_matches_stock_q_values():
    cfg = load_config("configs/gar1_default.yaml")
    warm = _synth_stream(300, seed=44, ep_len=50)
    live = _synth_stream(200, seed=45, ep_len=40)

    s_ref = MFEC(cfg, 4, device="cpu", seed=9)
    s_fast = StockMFECFastQ(cfg, 4, device="cpu", seed=9)
    s_ref.run_shared_warmup(warm)
    s_fast.run_shared_warmup(warm)

    rng = np.random.default_rng(5)
    for a, b in zip(live[:200], live[:200]):
        k = torch.randn(512)
        q_ref = s_ref._q_values(k)
        q_fast = s_fast._q_values(k)
        assert torch.allclose(q_ref, q_fast, atol=1e-5, rtol=1e-5)
        break
    # Compare q_values across 50 random unit-norm keys
    for _ in range(50):
        k = torch.randn(512)
        k = k / torch.linalg.vector_norm(k)
        assert torch.allclose(s_ref._q_values(k), s_fast._q_values(k), atol=1e-5, rtol=1e-5)


def _synth_stream(n: int, seed: int = 42, ep_len: int = 60):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:64, 0:64]
    out = []
    for i in range(n):
        bx = int(8 + ((i * 3.1) % 48))
        by = int(10 + ((i * 1.7) % 44))
        im = np.full((64, 64, 3), 30, dtype=np.uint8)
        im[by - 1 : by + 2, bx - 1 : bx + 2] = 255
        py = int(10 + ((i * 2.3) % 44))
        im[max(0, py - 3) : min(64, py + 3), 50:53] = 210
        nim = np.roll(im, 2, axis=1)
        term = (i + 1) % ep_len == 0
        out.append((im, int(i % 4), float((i % 9 == 0) - 0.2), nim, term, False))
    return out


def _hash_agent(a: MFEC) -> tuple:
    return (
        a.size,
        a.evicted_visits,
        a.total_updates,
        float(a.Q[: a.size].sum().item()) if a.size else 0.0,
        a.Q[: a.size].cpu().numpy().tobytes(),
        a.keys[: a.size].cpu().numpy().tobytes(),
        a.n[: a.size].cpu().numpy().tobytes(),
        a.tie_rng.get_state().numpy().tobytes(),
        a.eps_rng.get_state().numpy().tobytes(),
    )


def test_golden_equivalence_bk_vs_stock_mfec():
    cfg = load_config("configs/gar1_default.yaml")
    stream = _synth_stream(520, seed=7, ep_len=65)
    warm, live = stream[:400], stream[400:]

    stock = MFEC(cfg, 4, device="cpu", seed=5)
    stock.run_shared_warmup(warm)

    ext = ExternalKeyMFEC("B_k", cfg=cfg, action_dim=4, device="cpu", seed=5)
    ext.run_shared_warmup(warm)

    # Exact same warm-up keys and Q table
    assert stock.size == ext.size
    assert torch.equal(stock.keys[: stock.size], ext.keys[: ext.size])
    assert torch.allclose(stock.Q[: stock.size], ext.Q[: ext.size], atol=1e-5, rtol=1e-5)

    # Live episode sequence with identical observation frames and matching RNG draws
    rng_a = np.random.default_rng(123)
    act_match = 0
    n_live = 0
    for i, (im, _, r, nim, term, trunc) in enumerate(live):
        a1 = stock.act(im)
        a2 = ext.act(im)
        n_live += 1
        act_match += int(a1 == a2)
        stock.observe(r, nim, term, trunc)
        ext.observe(r, nim, term, trunc)
        if term or trunc:
            stock.end_episode()
            ext.end_episode()

    q_diff = float((stock.Q[: ext.size] - ext.Q[: ext.size]).abs().max().item()) if ext.size else 0.0
    assert ext.size == stock.size
    assert q_diff < 1e-3, f"Q divergence too high: {q_diff}"
    assert act_match / max(n_live, 1) >= 0.98, f"Action agreement too low: {act_match}/{n_live}"


def test_external_keys_norm_pointers_and_shared_lens_sha():
    cfg = load_config("configs/gar1_default.yaml")
    warm = _synth_stream(300, seed=11, ep_len=50)
    ptrs = {}
    shas = {}
    for kind in ("B_k", "A_16", "C_8x8"):
        a = ExternalKeyMFEC(kind, cfg=cfg, action_dim=4, device="cpu", seed=3)
        a.run_shared_warmup(warm)
        assert a.lens.lens_frozen
        shas[kind] = a.lens_sha256()
        ptrs[kind] = a.keys.data_ptr()
        if a.size > 1:
            norms = torch.linalg.vector_norm(a.keys[: a.size], dim=1)
            assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)
        # Force more writes + eviction beyond small capacity via shrink max_notes on test instance
        a.max_notes = max(10, a.size + 5)
        extra = _synth_stream(120, seed=99, ep_len=30)
        # Feed episodes via act/observe
        pos = 0
        while pos < len(extra):
            im, _, r, nim, term, trunc = extra[pos]
            a.act(im)
            a.observe(r, nim, term, trunc)
            pos += 1
            if term or trunc:
                a.end_episode()
        assert a.keys.data_ptr() == ptrs[kind]
    assert shas["B_k"] == shas["C_8x8"], "C_8x8 filter bank must be bit-identical to B_k lens for identical warm-up"


def test_eval_purity_and_weights_only_serialization(monkeypatch):
    def forbid(*args, **kwargs):
        raise RuntimeError("backprop forbidden")

    monkeypatch.setattr(torch.Tensor, "backward", forbid)
    cfg = load_config("configs/gar1_default.yaml")
    warm = _synth_stream(250, seed=21, ep_len=40)
    for kind in ("B_k", "A_16", "C_8x8"):
        a = ExternalKeyMFEC(kind, cfg=cfg, action_dim=4, device="cpu", seed=1)
        a.run_shared_warmup(warm)
        # Few live updates so tables non-trivial
        live = _synth_stream(120, seed=33, ep_len=30)
        for im, _, r, nim, term, trunc in live:
            aa = a.act(im)
            a.observe(r, nim, term, trunc)
            if term or trunc:
                a.end_episode()
        a.end_episode()

        before_train = _hash_agent(a)
        snap = a.snapshot_for_eval()
        before_snap_tables = snap.Q[: snap.size].numpy().tobytes(), snap.n[: snap.size].numpy().tobytes(), snap.size
        # Run 2 full greedy episodes on snapshot
        for ep in range(2):
            for j in range(60):
                frame = live[(ep * 30 + j) % len(live)][0]
                r_val = live[(ep * 30 + j) % len(live)][2]
                nxt_im = live[(ep * 30 + j + 1) % len(live)][3]
                act = snap.act(frame)
                snap.observe(r_val, nxt_im, j == 59, False)
            snap.end_episode()
        after_snap_tables = snap.Q[: snap.size].numpy().tobytes(), snap.n[: snap.size].numpy().tobytes(), snap.size
        assert before_snap_tables == after_snap_tables, f"{kind}: snapshot memory mutated during eval!"
        assert _hash_agent(a) == before_train, f"{kind}: training agent mutated by snapshot eval!"

        # weights_only round-trip
        buf = io.BytesIO()
        torch.save(a.state_dict(), buf)
        buf.seek(0)
        sd = torch.load(buf, map_location="cpu", weights_only=True)
        b = ExternalKeyMFEC(kind, cfg=cfg, action_dim=4, device="cpu", seed=1)
        b.load_state_dict(sd)
        assert torch.equal(a.Q[: a.size], b.Q[: b.size])
        assert torch.equal(a.keys[: a.size], b.keys[: b.size])
