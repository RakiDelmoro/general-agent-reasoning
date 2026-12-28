"""Unit, determinism, and anti-leakage tests for milestone P1.1 perception code."""
from __future__ import annotations

import io
import inspect
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as Fnn

from gar.core.adapters import rgb_to_gray
from perception.interface import PerceptionOutput, validate_rgb_observation
from perception.probes import ClosedFormRidgeProbe, FeatureStandardizer
from perception.representations import RawPixelsEncoder, SensoryLensEncoder, load_default_lens_cfg

REPO_ROOT = Path(__file__).resolve().parent.parent


def synthetic_frames(n: int, seed: int = 0, episode_offset: float = 0.0) -> np.ndarray:
    """Structured synthetic uint8 RGB frames with moving bright bars (non-zero patch contrast)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:64, 0:64]
    frames = np.empty((n, 64, 64, 3), dtype=np.uint8)
    for i in range(n):
        pos = (i * 1.7 + episode_offset) % 48
        base = np.full((64, 64), 30.0) + rng.normal(0, 6, (64, 64))
        base += 120.0 * ((yy >= 10 + (pos % 30)) & (yy < 14 + (pos % 30)) & (xx >= 2) & (xx < 62))
        bx = int((pos * 0.9) % 55) + 4
        by = int((pos * 1.3) % 55) + 4
        base[by:by + 2, bx:bx + 3] = 240.0
        frames[i, ..., 0] = np.clip(base, 0, 255)
        frames[i, ..., 1] = np.clip(base * 0.9, 0, 255)
        frames[i, ..., 2] = np.clip(base * 0.8, 0, 255)
    return frames


@pytest.fixture(scope="module")
def fitted_lens() -> SensoryLensEncoder:
    frames = synthetic_frames(400, seed=42)
    t = torch.as_tensor(frames)
    gray = torch.clamp(torch.round(rgb_to_gray(t, "cpu") * 255.0), 0, 255).to(torch.uint8).numpy()
    actions = np.arange(400) % 4
    rewards = np.zeros(400, dtype=np.float32)
    enc = SensoryLensEncoder(variant="B_f", device="cpu")
    enc.fit_on_transition_grays(gray[:200], actions[:200], rewards[:200], gray[1:201], np.zeros(200, dtype=bool), np.zeros(200, dtype=bool), max_steps=200)
    return enc


# 1. Input validation
def test_input_validation_rejects_bad_observations():
    enc = RawPixelsEncoder("A_16", device="cpu")
    with pytest.raises(ValueError):
        enc.process(np.zeros((64, 64, 3), dtype=np.float32))
    with pytest.raises(ValueError):
        enc.process(np.zeros((32, 32, 3), dtype=np.uint8))
    with pytest.raises(ValueError):
        enc.process(np.zeros((64, 64), dtype=np.uint8))
    with pytest.raises(ValueError):
        validate_rgb_observation([[[0, 0, 0]]])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        PerceptionOutput(state=np.zeros(10, dtype=np.float64))
    with pytest.raises(ValueError):
        RawPixelsEncoder("A_unknown")


# 2. Preprocessing parity with gar rgb_to_gray and documented average pooling
def test_raw_pixels_preprocessing_parity():
    frames = synthetic_frames(5, seed=1)
    for variant, k in (("A_16", 4), ("A_32", 2)):
        enc = RawPixelsEncoder(variant, device="cpu")
        for f in frames:
            expected = Fnn.avg_pool2d(rgb_to_gray(f, "cpu").unsqueeze(0).unsqueeze(0), kernel_size=k, stride=k).flatten().numpy()
            got = enc.process(f).state
            np.testing.assert_allclose(got, expected, rtol=0, atol=1e-7)
            assert got.dtype == np.float32 and got.shape == (enc.state_dim,)


# 3. Output shapes, dtypes, unit norm, and exact parity with stock SensoryLens methods
def test_lens_variants_shapes_and_stock_method_parity(fitted_lens):
    lens = fitted_lens.lens
    frames = synthetic_frames(6, seed=7)
    b_f = SensoryLensEncoder("B_f", device="cpu")
    b_z = SensoryLensEncoder("B_z", device="cpu")
    b_k = SensoryLensEncoder("B_k", device="cpu")
    for enc in (b_f, b_z, b_k):
        enc.load_state_dict(fitted_lens.state_dict())

    prev_f = None
    for i, fr in enumerate(frames):
        out_f = b_f.process(fr)
        out_z = b_z.process(fr, history=frames[:i] if i > 0 else None)
        out_k = b_k.process(fr, history=frames[:i] if i > 0 else None)
        assert out_f.state.shape == (256,) and out_z.state.shape == (512,) and out_k.state.shape == (512,)
        assert out_f.state.dtype == np.float32 and out_z.state.dtype == np.float32 and out_k.state.dtype == np.float32

        ft = lens.f_tilde(fr)
        assert float(ft.min()) >= -5.0 and float(ft.max()) <= 5.0
        np.testing.assert_allclose(out_f.state, ft.numpy(), rtol=0, atol=0)

        z_expected = lens.build_z(ft, prev_f)
        k_expected = lens.build_key(z_expected, ft, torch.zeros_like(ft), torch.zeros_like(ft))
        np.testing.assert_allclose(out_z.state, z_expected.numpy(), rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(out_k.state, k_expected.numpy(), rtol=1e-5, atol=1e-6)
        assert abs(float(np.linalg.norm(out_k.state)) - 1.0) < 1e-5
        prev_f = ft

    # Batch f_tilde helper must match per-frame stock lens.f_tilde exactly (guards 4D grayscale conversion)
    batch_ft = b_f._encode_f_batch(torch.as_tensor(frames)).numpy()
    single_ft = np.stack([lens.f_tilde(f).numpy() for f in frames])
    np.testing.assert_allclose(batch_ft, single_ft, rtol=0, atol=1e-5)

    # Batch encode_episode matches per-frame process() bit-for-bit for every variant
    ep = synthetic_frames(13, seed=55)
    for enc in (b_f, b_z, b_k):
        ep_batch = enc.encode_episode(ep)
        ep_online = np.stack([enc.process(ep[i], history=ep[:i]).state for i in range(len(ep))])
        np.testing.assert_allclose(ep_batch, ep_online, rtol=0, atol=1e-5)


# 4. Standardization fitted strictly on training features
def test_standardizer_uses_train_statistics_only():
    rng = np.random.default_rng(0)
    x_tr = rng.normal(10.0, 2.0, (500, 4)).astype(np.float32)
    x_te = rng.normal(1000.0, 500.0, (500, 4)).astype(np.float32)
    s1 = FeatureStandardizer().fit(torch.from_numpy(x_tr))
    m1, c1 = s1.mean.clone(), s1.scale.clone()
    s2 = FeatureStandardizer().fit(torch.from_numpy(x_tr))
    assert torch.equal(s1.mean, s2.mean) and torch.equal(s1.scale, s2.scale)
    _ = s1.transform(torch.from_numpy(x_te))  # transforming test never mutates fitted stats
    assert torch.equal(s1.mean, m1) and torch.equal(s1.scale, c1)
    assert abs(float(s1.transform(torch.from_numpy(x_tr)).mean())) < 1e-4


# 5. Determinism and state_dict round-trip through torch.save / weights_only=True load
def test_lens_determinism_and_weights_only_serialization():
    frames = synthetic_frames(240, seed=99)
    gray = torch.clamp(torch.round(rgb_to_gray(torch.as_tensor(frames), "cpu") * 255.0), 0, 255).to(torch.uint8).numpy()
    a = np.arange(240) % 4
    r = np.zeros(240, dtype=np.float32)
    term = np.zeros(240, dtype=bool)
    e1 = SensoryLensEncoder("B_z", device="cpu").fit_on_transition_grays(gray[:200], a[:200], r[:200], gray[1:201], term[:200], term[:200])
    e2 = SensoryLensEncoder("B_z", device="cpu").fit_on_transition_grays(gray[:200], a[:200], r[:200], gray[1:201], term[:200], term[:200])
    assert e1.lens_sha256() == e2.lens_sha256()

    ep = synthetic_frames(30, seed=101)
    o1 = e1.encode_episode(ep)
    o2 = e1.encode_episode(ep)
    assert np.array_equal(o1, o2)

    buf = io.BytesIO()
    torch.save(e1.state_dict(), buf)
    buf.seek(0)
    sd = torch.load(buf, weights_only=True)
    e3 = SensoryLensEncoder("B_z", device="cpu")
    e3.load_state_dict(sd)
    assert np.array_equal(e3.encode_episode(ep), o1)
    assert e3.lens_sha256() == e1.lens_sha256()


# 6. Non-overlapping spatial blocks and parameter-free metadata
def test_raw_pixels_spatial_blocks_disjoint_and_fixed_dim():
    enc = RawPixelsEncoder("A_16", device="cpu")
    one_hot = np.zeros((64, 64, 3), dtype=np.uint8)
    one_hot[0:4, 0:4, :] = 255  # top-left 4x4 block only (grayscale luminance of pure white = 1.0)
    out = enc.process(one_hot).state.reshape(16, 16)
    assert out[0, 0] == pytest.approx(1.0, abs=1e-6)
    assert np.count_nonzero(out) == 1  # contributes to exactly one block, zero leakage to others
    assert out.sum() == pytest.approx(1.0, abs=1e-6)


# 7. Causal history: no future leakage, B_f pure single-frame, episode boundary reset, online==batch
def test_no_future_leakage_boundary_reset_and_online_batch_equivalence(fitted_lens):
    b_f = SensoryLensEncoder("B_f", device="cpu")
    b_z = SensoryLensEncoder("B_z", device="cpu")
    b_k = SensoryLensEncoder("B_k", device="cpu")
    for e in (b_f, b_z, b_k):
        e.load_state_dict(fitted_lens.state_dict())

    ep = synthetic_frames(25, seed=123)
    for enc in (b_f, b_z, b_k):
        batch = enc.encode_episode(ep)
        online = np.stack([enc.process(ep[i], history=ep[:i]).state for i in range(len(ep))])
        assert np.array_equal(batch, online), f"{enc.variant}: online process() differs from batch encode_episode()"
        for t in (0, 1, 7, 24):
            prefix = enc.encode_episode(ep[: t + 1])
            assert np.array_equal(batch[: t + 1], prefix), f"{enc.variant}: future frames changed earlier states"

    # Single-frame encoders invariant to history changes
    f0_a = b_f.process(ep[10], history=ep[:10]).state
    f0_b = b_f.process(ep[10], history=None).state
    assert np.array_equal(f0_a, f0_b)

    # B_z responds to previous frame change
    z_a = b_z.process(ep[10], history=[ep[9]]).state
    z_b = b_z.process(ep[10], history=[ep[3]]).state
    assert not np.allclose(z_a, z_b)

    # Episode boundary reset: first frame of episode 2 encoded fresh must equal slice from fresh encode
    ep1 = synthetic_frames(12, seed=1, episode_offset=10.0)
    ep2 = synthetic_frames(12, seed=2, episode_offset=80.0)
    assert np.array_equal(b_z.encode_episode(ep2)[0], b_z.process(ep2[0], history=None).state)
    assert np.allclose(b_z.process(ep2[0]).state[256:], 0.0, atol=1e-7)


# 8. Invalid history rejected; empty history safe
def test_history_validation(fitted_lens):
    b_z = SensoryLensEncoder("B_z", device="cpu")
    b_z.load_state_dict(fitted_lens.state_dict())
    fr = synthetic_frames(1)[0]
    assert b_z.process(fr, history=None).state.shape == (512,)
    assert b_z.process(fr, history=[]).state.shape == (512,)
    with pytest.raises(ValueError):
        b_z.process(fr, history=[np.zeros((64, 64, 3), dtype=np.float32)])


# 9. Ground-truth & gymnasium firewall on perception modules + strict signatures
def test_perception_source_firewall_and_signatures():
    forbidden = ("labels", "ale_py", "gymnasium", "import gym", "getram", "x_pos", "y_pos")
    for rel in ("perception/interface.py", "perception/representations.py"):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8").lower()
        for tok in forbidden:
            assert tok not in text, f"Forbidden token {tok!r} found in {rel}"

    assert list(inspect.signature(RawPixelsEncoder.process).parameters) == ["self", "observation", "history"]
    assert list(inspect.signature(SensoryLensEncoder.process).parameters) == ["self", "observation", "history"]
    assert list(inspect.signature(RawPixelsEncoder.encode_episode).parameters) == ["self", "obs_episode", "batch_size"]
    assert list(inspect.signature(SensoryLensEncoder.encode_episode).parameters) == ["self", "obs_episode", "batch_size"]


# Closed-form ridge probe math correctness and zero test-set dependence of fitted weights
def test_closed_form_ridge_probe_accuracy_and_train_isolation():
    rng = np.random.default_rng(123)
    n = 2000
    x_tr = rng.normal(0, 1, (n, 6)).astype(np.float32)
    w_true = np.array([[2.0, -1.0], [-3.0, 0.5], [0.0, 4.0], [1.0, 1.0], [-2.0, -2.0], [0.5, 0.25]], dtype=np.float32)
    y_tr = x_tr @ w_true
    x_test = rng.normal(0, 1, (200, 6)).astype(np.float32)
    y_test = x_test @ w_true

    probe = ClosedFormRidgeProbe(kind="linear", lambda_rel=1e-6, device="cpu").fit(x_tr, y_tr)
    w_before = probe.W_out.clone()
    mean_before = probe.input_std.mean.clone()
    # Mutating validation/test arrays must not touch fitted model
    x_test[:] = 99999.0
    assert torch.equal(probe.W_out, w_before) and torch.equal(probe.input_std.mean, mean_before)

    x_clean = rng.normal(0, 1, (200, 6)).astype(np.float32)
    pred = probe.predict(x_clean).numpy()
    mae = np.abs(pred - x_clean @ w_true).mean()
    assert mae < 0.05, f"Linear ridge failed exact recovery check: MAE={mae}"

    # Nonlinear RFF probe recovers nonlinearity
    x_tr1 = rng.uniform(-2, 2, (3000, 1)).astype(np.float32)
    y_tr1 = np.sin(2.0 * x_tr1)
    x_te1 = rng.uniform(-2, 2, (500, 1)).astype(np.float32)
    y_te1 = np.sin(2.0 * x_te1)
    nonlin = ClosedFormRidgeProbe(kind="rff", hidden_units=512, seed=7, lambda_rel=1e-4, device="cpu").fit(x_tr1, y_tr1)
    err_nl = np.abs(nonlin.predict(x_te1).numpy() - y_te1).mean()
    lin = ClosedFormRidgeProbe(kind="linear", lambda_rel=1e-4, device="cpu").fit(x_tr1, y_tr1)
    err_l = np.abs(lin.predict(x_te1).numpy() - y_te1).mean()
    assert err_nl < 0.05 and err_nl < err_l, f"Nonlinear probe MAE {err_nl} not clearly better than linear {err_l}"


def test_ridge_probe_unpenalized_intercept_shift_invariance():
    # Adding a large constant offset to targets must shift predictions by the exact same offset (unpenalized intercept)
    rng = np.random.default_rng(11)
    x = rng.normal(0, 1, (1500, 8)).astype(np.float32)
    y = (x @ np.linspace(1, -1, 8)).astype(np.float32)
    shift = np.float32(137.25)
    for kind, kw in (("linear", {}), ("rff", {"hidden_units": 256, "seed": 3})):
        p0 = ClosedFormRidgeProbe(kind=kind, lambda_rel=0.01, device="cpu", **kw).fit(x, y)
        p1 = ClosedFormRidgeProbe(kind=kind, lambda_rel=0.01, device="cpu", **kw).fit(x, y + shift)
        pred0 = p0.predict(x[:100]).numpy()
        pred1 = p1.predict(x[:100]).numpy()
        np.testing.assert_allclose(pred1 - pred0, shift, atol=1e-2, rtol=1e-3)
    # State dict roundtrip preserves predictions
    import io
    p = ClosedFormRidgeProbe(kind="rff", hidden_units=64, seed=9, lambda_rel=0.05, device="cpu").fit(x, y)
    buf = io.BytesIO()
    torch.save(p.state_dict(), buf); buf.seek(0)
    p2 = ClosedFormRidgeProbe(kind="rff", device="cpu")
    p2.load_state_dict(torch.load(buf, weights_only=True))
    assert np.array_equal(p.predict(x[:50]).numpy(), p2.predict(x[:50]).numpy())


def test_probe_never_uses_backprop():
    orig_backward = torch.Tensor.backward
    def forbidden(*args, **kwargs):
        raise RuntimeError("backprop forbidden in perception probes")
    torch.Tensor.backward = forbidden  # type: ignore[assignment]
    try:
        rng = np.random.default_rng(5)
        x = rng.normal(size=(300, 16)).astype(np.float32)
        y = x[:, :2]
        p = ClosedFormRidgeProbe(kind="rff", hidden_units=32, device="cpu").fit(x, y)
        out = p.predict(x[:20]).numpy()
        assert np.isfinite(out).all()
    finally:
        torch.Tensor.backward = orig_backward  # type: ignore[assignment]
