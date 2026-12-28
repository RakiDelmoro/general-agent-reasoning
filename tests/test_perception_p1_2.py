"""Unit and integration tests for P1.2 (Spatial Organization & Pooling)."""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

import experiments.p1.run_p1_2 as rp2
from perception.probes import CosineKNNProbe
from perception.representations import RawPixelsEncoder, SensoryLensEncoder, SpatialSensoryEncoder

try:
    from test_p1_1_runner_smoke import _write_fake_dataset
except ImportError:  # pragma: no cover
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_p1_1_runner_smoke import _write_fake_dataset


@pytest.fixture(scope="module")
def tiny_lens_cpu() -> SensoryLensEncoder:
    rng = np.random.default_rng(123)
    from gar.core.adapters import gray_to_uint8, rgb_to_gray
    rgb = rng.integers(20, 240, size=(30, 64, 64, 3), dtype=np.uint8)
    obs = gray_to_uint8(rgb_to_gray(rgb, "cpu")).numpy()
    nobs = np.roll(obs, 1, axis=2)
    enc = SensoryLensEncoder("B_f", device="cpu")
    enc.fit_on_transition_grays(
        obs, rng.integers(0, 4, size=30), np.zeros(30), nobs, np.zeros(30, dtype=bool), np.zeros(30, dtype=bool),
        max_steps=30,
    )
    return enc


def test_bin_slices_exact_partitions():
    assert SpatialSensoryEncoder.bin_slices(4) == [(0, 4), (4, 8), (8, 11), (11, 15)]
    assert SpatialSensoryEncoder.bin_slices(2) == [(0, 8), (8, 15)]
    s8 = SpatialSensoryEncoder.bin_slices(8)
    assert len(s8) == 8
    assert [b - a for a, b in s8] == [2, 2, 2, 2, 1, 2, 2, 2]
    flat = [i for a, b in s8 for i in range(a, b)]
    assert flat == list(range(15))


def test_spatial_encoder_pooled_math_shapes_and_unpooled(tiny_lens_cpu):
    rng = np.random.default_rng(5)
    frames = rng.integers(0, 255, size=(5, 64, 64, 3), dtype=np.uint8)
    lens_sd = tiny_lens_cpu.state_dict()

    for variant, expected_dim in (("C_2x2", 64), ("C_4x4_disjoint", 256), ("C_8x8", 1024)):
        enc = SpatialSensoryEncoder(variant, device="cpu")
        enc.lens.load_state_dict(lens_sd["lens"])
        with pytest.raises(RuntimeError, match="fit_normalization"):
            enc.encode_episode(frames)

        # Fit normalization on Train-style episode arrays
        enc.fit_normalization_on_episodes([frames[:3], frames[3:]])
        assert enc.mu_c.shape == (expected_dim,) and enc.sigma_c.shape == (expected_dim,)
        assert np.all(enc.sigma_c.numpy() >= 0)

        # Verify pooled mean against explicit hand slice averages on unpooled resp
        gray = torch.stack([torch.from_numpy(frames[i, :, :, 0].astype(np.float32) / 255.0) for i in range(5)])
        resp = enc.unpooled_resp_from_gray(gray)
        assert resp.shape == (5, 16, 15, 15)
        bins = enc.bin_slices(enc.k)
        pooled_mat = enc.pooled_unnorm_from_resp(resp)
        assert pooled_mat.shape == (5, expected_dim)
        # Hand-check element (filter 3, row-bin 1, col-bin 2)
        rb = min(1, enc.k - 1)
        cb = min(1, enc.k - 1)
        r0, r1 = bins[rb]
        c0, c1 = bins[cb]
        expected_val = resp[0, 3, r0:r1, c0:c1].mean().item()
        idx_flat = (3 * enc.k + rb) * enc.k + cb
        assert abs(pooled_mat[0, idx_flat].item() - expected_val) < 1e-5

        out = enc.encode_episode(frames)
        assert out.shape == (5, expected_dim) and out.dtype == np.float32
        assert np.all(np.isfinite(out)) and np.max(np.abs(out)) <= 5.0 + 1e-6
        # Determinism across calls
        np.testing.assert_array_equal(out, enc.encode_episode(frames))
        # process() single frame equals encode_episode
        p_out = enc.process(frames[0])
        np.testing.assert_allclose(p_out.state, out[0], atol=1e-5)
        assert p_out.metadata["feature_dimensions"] == expected_dim

        # Round-trip state_dict preserves output bit-for-bit
        enc2 = SpatialSensoryEncoder(variant, device="cpu")
        enc2.load_state_dict(enc.state_dict())
        np.testing.assert_array_equal(enc2.encode_episode(frames), out)


def test_spatial_encoder_input_validation(tiny_lens_cpu):
    enc = SpatialSensoryEncoder("C_4x4_disjoint", device="cpu")
    enc.lens.load_state_dict(tiny_lens_cpu.state_dict()["lens"])
    enc.fit_normalization_on_episodes([np.zeros((2, 64, 64, 3), dtype=np.uint8)])
    with pytest.raises(ValueError):
        enc.process(np.zeros((32, 32, 3), dtype=np.uint8))
    with pytest.raises(ValueError):
        enc.process(np.zeros((64, 64), dtype=np.uint8))
    with pytest.raises(ValueError):
        SpatialSensoryEncoder("C_99x99", device="cpu")
    # C variants must ignore history argument (single-frame representation) identically
    f0 = np.zeros((64, 64, 3), dtype=np.uint8)
    hist = [np.full((64, 64, 3), 200, dtype=np.uint8)]
    assert np.array_equal(enc.process(f0, history=None).state, enc.process(f0, history=hist).state)


def test_cosine_knn_probe_exactness_and_serialization():
    # 6 points along a simple line; L2-normalized dot products favor closer directions
    x_tr = np.array([[1.0, 0.0], [0.99, 0.05], [0.98, 0.1], [0.0, 1.0], [0.0, 0.98], [-1.0, 0.0]], dtype=np.float32)
    y_tr = np.array([10.0, 11.0, 12.0, 20.0, 21.0, 30.0], dtype=np.float32)
    probe = CosineKNNProbe(k=1, device="cpu").fit(x_tr, y_tr)
    p1 = probe.predict(np.array([[0.99, 0.06]], dtype=np.float32)).squeeze(-1).numpy()
    assert p1[0] == pytest.approx(11.0)

    # Multi-k consistency with individual predict calls
    q = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    multi = probe.predict_multi_k(q, k_list=(1, 3, 5))
    for k in (1, 3, 5):
        single = probe.predict(q, k=k)
        np.testing.assert_allclose(multi[k].numpy(), single.numpy(), atol=1e-6)

    sd = probe.state_dict()
    p2 = CosineKNNProbe(device="cpu")
    p2.load_state_dict(sd)
    np.testing.assert_allclose(p2.predict(q, k=3).numpy(), probe.predict(q, k=3).numpy(), atol=1e-7)
    with pytest.raises(ValueError):
        probe.predict(q, k=100)


def _fake_ci(lo: float, hi: float) -> dict:
    return {"ci95_low": lo, "ci95_high": hi, "mean_diff": 0.5 * (lo + hi)}


def test_h2_verdict_truth_tables():
    # Supported case for C_4x4 vs B_f
    sup_cis = {"ball_x": _fake_ci(-3.0, -1.0), "ball_y": _fake_ci(-1.5, -0.2), "our_paddle_y": _fake_ci(-1.0, 0.5), "__mean_primary__": _fake_ci(-2.0, -1.0)}
    assert rp2.label_c4_vs_bf_for_probe(sup_cis) == "Supported"

    # ball_x improves, ball_y null -> Mixed
    mix_cis = {"ball_x": _fake_ci(-3.0, -1.0), "ball_y": _fake_ci(-0.5, 0.5), "our_paddle_y": _fake_ci(-0.5, 0.5), "__mean_primary__": _fake_ci(-1.0, 0.1)}
    assert rp2.label_c4_vs_bf_for_probe(mix_cis) == "Mixed"

    # Null case
    null_cis = {"ball_x": _fake_ci(-0.5, 0.5), "ball_y": _fake_ci(-0.5, 0.5), "our_paddle_y": _fake_ci(-0.5, 0.5), "__mean_primary__": _fake_ci(-0.3, 0.3)}
    assert rp2.label_c4_vs_bf_for_probe(null_cis) == "Null"

    # Worse beyond tau case
    worse_cis = {"ball_x": _fake_ci(2.5, 3.5), "ball_y": _fake_ci(-0.5, 0.5), "our_paddle_y": _fake_ci(3.0, 4.0), "__mean_primary__": _fake_ci(1.0, 2.5)}
    assert rp2.label_c4_vs_bf_for_probe(worse_cis) == "Not supported"

    # Overall verdicts
    c8_good = {"ball_x": _fake_ci(-3, -1), "ball_y": _fake_ci(-2, -0.5), "our_paddle_y": _fake_ci(-0.5, 0.4)}
    c8_null = {"ball_x": _fake_ci(-0.2, 0.2), "ball_y": _fake_ci(-0.2, 0.2), "our_paddle_y": _fake_ci(-0.2, 0.2)}

    assert rp2.compute_h2_verdict({"linear": "Supported", "rff_512": "Supported"}, {"linear": c8_null, "rff_512": c8_null}, {"C_2x2": -0.1})["verdict"] == "Supported"
    # Supported on one probe, Null on other (not Not supported) -> Mixed (i)
    assert rp2.compute_h2_verdict({"linear": "Supported", "rff_512": "Null"}, {"linear": c8_null, "rff_512": c8_null}, {"C_2x2": 2.0})["verdict"] == "Mixed"
    # Both H2a Null, but C_8x8 beats B_f on ball_x/y -> Mixed (ii)
    assert rp2.compute_h2_verdict({"linear": "Null", "rff_512": "Null"}, {"linear": c8_good, "rff_512": c8_good}, {"C_2x2": 2.0})["verdict"] == "Mixed"
    # All C variants worsen mean MAE on linear -> Falsified
    assert rp2.compute_h2_verdict({"linear": "Not supported", "rff_512": "Not supported"}, {"linear": c8_null, "rff_512": c8_null}, {"C_2x2": 0.4, "C_4x4_disjoint": 0.3, "C_8x8": 0.2})["verdict"] == "Falsified"
    # Neither -> Null
    assert rp2.compute_h2_verdict({"linear": "Null", "rff_512": "Null"}, {"linear": c8_null, "rff_512": c8_null}, {"C_2x2": -0.2})["verdict"] == "Null"


@pytest.mark.slow
def test_p1_2_end_to_end_git_and_remote_freeze_gates(tmp_path, monkeypatch):
    ds = tmp_path / "dataset"
    work = tmp_path / "work"
    fjson = tmp_path / "P1_2_FROZEN_CONFIG.json"
    outj = tmp_path / "out_p1_2.json"
    ds.mkdir()
    work.mkdir()
    _write_fake_dataset(ds, n_tr=4, n_va=3, n_te=5, steps=40)
    monkeypatch.setattr(rp2, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(rp2, "LAMBDA_GRID", (0.01, 0.1))
    monkeypatch.setattr(rp2, "KNN_K_GRID", (1, 3))
    monkeypatch.setattr(rp2, "BOOTSTRAP_RESAMPLES", 100)

    repo = tmp_path
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
    (repo / ".gitignore").write_text("work/\ndataset/\nbare_remote.git/\n")
    subprocess.run(["git", "add", ".gitignore"], cwd=repo, check=True)
    subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

    bare = tmp_path / "bare_remote.git"
    bare.mkdir()
    subprocess.run(["git", "init", "--bare", str(bare)], check=True, capture_output=True)
    subprocess.run(["git", "remote", "add", "origin", str(bare)], cwd=repo, check=True)
    subprocess.run(["git", "push", "-u", "origin", "main"], cwd=repo, check=True, capture_output=True)

    # fit-select runs without touching test rows
    rp2.stage_fit_select("cpu", ds, work, fjson, check_remote_push_at_test=True)
    assert fjson.is_file()

    # Uncommitted freeze -> evaluate-test must refuse BEFORE touching Test
    with pytest.raises(RuntimeError, match="dirty|tracked"):
        rp2.stage_evaluate_test("cpu", ds, work, fjson, outj)

    # Commit freeze locally but DO NOT push -> evaluate-test must refuse (unpushed freeze gate)
    subprocess.run(["git", "add", str(fjson)], cwd=repo, check=True)
    subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-m", "freeze"], cwd=repo, check=True, capture_output=True)
    with pytest.raises(RuntimeError, match="origin/main"):
        rp2.stage_evaluate_test("cpu", ds, work, fjson, outj)
    assert not outj.is_file()

    # Push freeze to origin/main -> gates pass and Test evaluates once
    subprocess.run(["git", "push", "origin", "main"], cwd=repo, check=True, capture_output=True)
    rp2.stage_evaluate_test("cpu", ds, work, fjson, outj)
    res = rp2.load_json(outj)
    assert res["h2_verdict"]["verdict"] in ("Supported", "Mixed", "Null", "Falsified")
    for m in rp2.METHODS:
        for pk in rp2.ALL_PROBE_KINDS:
            for tgt in rp2.REG_TARGETS:
                val = res["methods"][m][pk]["targets"][tgt]["mae"]
                assert np.isfinite(val) and val >= 0.0
