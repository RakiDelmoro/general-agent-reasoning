"""End-to-end smoke test of P1.1 fit-select/evaluate-test separation on tiny synthetic splits."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

import experiments.p1.run_p1_1 as rp


def _write_fake_dataset(d: Path, n_tr: int = 4, n_va: int = 3, n_te: int = 36, steps: int = 40) -> None:
    rng = np.random.default_rng(7)
    obs_l, nobs_l, a_l, r_l, t_l, tr_l, eid_l, st_l = [], [], [], [], [], [], [], []
    lbl_l = []
    yy, xx = np.mgrid[0:64, 0:64]
    ep_idx = 0
    all_eids = []
    for n_ep, base_seed in ((n_tr, 0), (n_va, 100), (n_te, 200)):
        for j in range(n_ep):
            pos0 = float((ep_idx * 5) % 45)
            for s in range(steps):
                py = (pos0 + s * 1.5) % 50.0 + 7.0
                by = (pos0 * 0.7 + s * 2.2) % 50.0 + 7.0
                bx = (pos0 + s * 3.0) % 50.0 + 7.0
                im = np.full((64, 64, 3), 35, dtype=np.uint8)
                # Place bright paddle (row py) on right and ball (bx,by) so features carry signal
                pyi = int(py)
                bxi, byi = int(bx), int(by)
                im[max(0, pyi - 2):min(64, pyi + 3), 46:50] = 220
                im[max(0, byi - 1):min(64, byi + 1), max(0, bxi - 1):min(64, bxi + 1)] = 255
                nim = np.roll(im, 1, axis=1)
                obs_l.append(im); nobs_l.append(nim)
                a_l.append(int(s % 4)); r_l.append(float(s % 30 == 0)); t_l.append(s == steps - 1); tr_l.append(False)
                eid_l.append(ep_idx); st_l.append(s)
                bp = np.array((s % 5 != 0), dtype=bool)
                lbl_l.append((
                    bp,
                    float(np.where(bp, bx, 32.0)), float(np.where(bp, by, 32.0)), py, 12.0 + 3 * np.sin(s),
                    np.array([bx if bp else 32.0, by if bp else 32.0, py, 32.0 + 0.2 * s], dtype=np.float32),
                    np.array([bx, by, py, 32.0 + 0.2 * (s + 1)], dtype=np.float32),
                    np.array([32.0, 32.0, 32.0, 32.0], dtype=np.float32),
                    np.array([32.0, 32.0, 32.0, 32.0], dtype=np.float32),
                    bool(bp), np.float32(0.0), np.float32(0.0),
                ))
            ep_idx += 1
    all_eids = list(range(ep_idx))
    data_keys = {
        "obs": np.asarray(obs_l, dtype=np.uint8),
        "next_obs": np.asarray(nobs_l, dtype=np.uint8),
        "action": np.asarray(a_l, dtype=np.int64),
        "reward": np.asarray(r_l, dtype=np.float32),
        "terminated": np.asarray(t_l, dtype=bool),
        "truncated": np.asarray(tr_l, dtype=bool),
        "episode_id": np.asarray(eid_l, dtype=np.int64),
        "step_in_episode": np.asarray(st_l, dtype=np.int64),
    }
    np.savez(d / "data.npz", **data_keys)
    lbl_keys = {
        "ball_present": np.array([x[0] for x in lbl_l], dtype=bool),
        "vel_valid": np.array([x[9] for x in lbl_l], dtype=bool),
        "ball_x_64": np.array([x[1] for x in lbl_l], dtype=np.float32),
        "ball_y_64": np.array([x[2] for x in lbl_l], dtype=np.float32),
        "our_paddle_y_64": np.array([x[3] for x in lbl_l], dtype=np.float32),
        "cpu_paddle_y_64": np.array([x[4] for x in lbl_l], dtype=np.float32),
        "next_ball_x_64": np.array([x[5][0] for x in lbl_l], dtype=np.float32),
        "next_ball_y_64": np.array([x[5][1] for x in lbl_l], dtype=np.float32),
        "next_our_paddle_y_64": np.array([x[5][2] for x in lbl_l], dtype=np.float32),
        "next_cpu_paddle_y_64": np.array([x[5][3] for x in lbl_l], dtype=np.float32),
        "agent_score": np.zeros(len(lbl_l), dtype=np.int64),
        "cpu_score": np.zeros(len(lbl_l), dtype=np.int64),
        "serve_timer": np.zeros(len(lbl_l), dtype=np.int64),
        "px_ball_x_64": np.array([x[1] for x in lbl_l], dtype=np.float32),
        "px_ball_y_64": np.array([x[2] for x in lbl_l], dtype=np.float32),
        "px_ball_detected": np.array([x[0] for x in lbl_l], dtype=bool),
        "px_our_paddle_y_64": np.array([x[3] for x in lbl_l], dtype=np.float32),
        "px_our_paddle_ok": np.ones(len(lbl_l), dtype=bool),
        "px_cpu_paddle_y_64": np.array([x[4] for x in lbl_l], dtype=np.float32),
        "px_cpu_paddle_ok": np.ones(len(lbl_l), dtype=bool),
        "vx_64": np.zeros(len(lbl_l), dtype=np.float32),
        "vy_64": np.zeros(len(lbl_l), dtype=np.float32),
    }
    np.savez(d / "labels.npz", **lbl_keys)
    splits = {"train": list(range(0, n_tr)), "validation": list(range(n_tr, n_tr + n_va)), "test": list(range(n_tr + n_va, n_tr + n_va + n_te))}
    (d / "splits.json").write_text(json.dumps(splits))
    def sh(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()
    manifest = {
        "data_npz_sha256": sh(d / "data.npz"), "labels_npz_sha256": sh(d / "labels.npz"),
        "splits_json_sha256": sh(d / "splits.json"),
        "split_episode_counts": {"train": n_tr, "validation": n_va, "test": n_te},
        "split_env_seed_ranges": {"train": [50_000, 50_000 + n_tr - 1], "validation": [60_000, 60_000 + n_va - 1], "test": [70_000, 70_000 + n_te - 1]},
    }
    (d / "manifest.json").write_text(json.dumps(manifest))
    (d / "validation_report.json").write_text(json.dumps({"passed": True}))


@pytest.mark.slow
def test_p1_1_runner_smoke_and_git_freeze_gate(tmp_path, monkeypatch):
    ds = tmp_path / "dataset"
    work = tmp_path / "work"
    fjson = tmp_path / "P1_1_FROZEN_CONFIG.json"
    ds.mkdir(); work.mkdir()
    # Use n_te=4 episodes; patch stage hard assert via small helper: temporarily use 36 test episodes of 12 steps to satisfy count
    _write_fake_dataset(ds, n_tr=4, n_va=3, n_te=36, steps=12)

    monkeypatch.setattr(rp, "DATASET_DIR", ds)
    monkeypatch.setattr(rp, "WORK_DIR", work)
    monkeypatch.setattr(rp, "FROZEN_JSON", fjson)
    monkeypatch.setattr(rp, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(rp, "LAMBDA_GRID", (0.1, 1.0))
    monkeypatch.setattr(rp, "BOOTSTRAP_RESAMPLES", 200)
    import subprocess
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    (tmp_path / ".gitignore").write_text("work/\ndataset/\n")
    subprocess.run(["git", "add", ".gitignore"], cwd=tmp_path, check=True)
    subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-m", "init"], cwd=tmp_path, check=True, capture_output=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    rp.stage_fit_select(device)
    assert fjson.is_file()
    fc = json.loads(fjson.read_text())
    assert "B_f" in fc["validation_metrics"]

    # Gate 1: evaluate-test MUST refuse when frozen JSON is not tracked/committed in git
    with pytest.raises(RuntimeError):
        rp.stage_evaluate_test("cpu")
    assert not (work / "p1_1_test_results.json").exists(), "Test results were produced despite failing freeze gate!"

    # Now commit frozen config into the isolated temporary git repo -> gate must open
    subprocess.run(["git", "add", ".gitignore", "P1_1_FROZEN_CONFIG.json"], cwd=tmp_path, check=True)
    subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-m", "freeze"], cwd=tmp_path, check=True, capture_output=True)

    # Gate 2: mutating frozen JSON after commit must also refuse
    fjson.write_text(fjson.read_text() + "\n")
    with pytest.raises(RuntimeError):
        rp.stage_evaluate_test("cpu")
    # Restore exact committed content via git checkout on the temp file
    subprocess.run(["git", "checkout", "--", "P1_1_FROZEN_CONFIG.json"], cwd=tmp_path, check=True)

    rp.stage_evaluate_test(device)
    res_path = work / "p1_1_test_results.json"
    assert res_path.is_file(), "Committed clean frozen config did not produce test results"
    res = json.loads(res_path.read_text())
    assert "h1_verdicts" in res and "linear" in res["h1_verdicts"]
