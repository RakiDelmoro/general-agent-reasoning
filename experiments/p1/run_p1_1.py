"""Experiment P1.1: Raw downsampled pixels vs Existing GAR Sensory Lens.

Two strictly separated stages:
  --stage fit-select     Fits encoders and probes on Train, selects lambda_rel on Validation.
                         NEVER reads or encodes Test rows. Writes frozen config & weights.
  --stage evaluate-test  Refuses to run unless frozen config is committed cleanly in git and
                         dataset checksums match. Loads frozen weights, encodes Test once,
                         predicts once, computes episode-cluster bootstrap CIs and H1 verdict.

Run with agent venv: .venv/bin/python -m experiments.p1.run_p1_1 --stage ...
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from gar.core.adapters import gray_to_uint8, rgb_to_gray
from perception.probes import ClosedFormRidgeProbe
from perception.representations import RawPixelsEncoder, SensoryLensEncoder

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DATASET_DIR = REPO_ROOT / "results" / "p1" / "dataset"
WORK_DIR = REPO_ROOT / "results" / "p1"
FROZEN_JSON = REPO_ROOT / "docs" / "research" / "P1_1_FROZEN_CONFIG.json"

METHODS = ("A_16", "A_32", "B_f", "B_z", "B_k")
PRIMARY_H1_METHODS = ("A_16", "A_32", "B_f")
REG_TARGETS = ("ball_x", "ball_y", "our_paddle_y", "cpu_paddle_y", "separation_y")
BALL_POS_TARGETS = ("ball_x", "ball_y")
PADDLE_POS_TARGETS = ("our_paddle_y", "cpu_paddle_y")
ALL_POS_TARGETS = ("ball_x", "ball_y", "our_paddle_y", "cpu_paddle_y")
PROBE_KINDS = ("linear", "rff_512", "rff_128")
LAMBDA_GRID = (1e-4, 1e-3, 0.01, 0.1, 1.0, 10.0)
RFF_SEED = 20261228
TAU_POS = 2.0
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20261228

TARGET_LABEL_COL = {
    "ball_x": "ball_x_64",
    "ball_y": "ball_y_64",
    "our_paddle_y": "our_paddle_y_64",
    "cpu_paddle_y": "cpu_paddle_y_64",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def git_head() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()


def git_tree_clean() -> bool:
    out = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all"], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout
    return out.strip() == ""


def load_manifest_and_splits() -> tuple[dict, dict, dict]:
    manifest = json.loads((DATASET_DIR / "manifest.json").read_text(encoding="utf-8"))
    splits = json.loads((DATASET_DIR / "splits.json").read_text(encoding="utf-8"))
    val_rep = json.loads((DATASET_DIR / "validation_report.json").read_text(encoding="utf-8"))
    if not val_rep.get("passed", False):
        raise RuntimeError("Dataset validation_report.json did not pass. Refusing to run experiments.")
    return manifest, splits, val_rep


def load_split_rows(split_ids: list[int]) -> dict[str, np.ndarray]:
    """Load ONLY rows belonging to allowed episode IDs (never touches other splits' rows)."""
    id_arr = np.asarray(split_ids, dtype=np.int64)
    out: dict[str, np.ndarray] = {}
    with np.load(DATASET_DIR / "data.npz") as dz:
        eid_all = dz["episode_id"]
        # Verify episodes stored contiguously and in ascending order so boolean mask selects exact rows
        assert np.all(np.diff(eid_all) >= 0), "episode_id not monotonically non-decreasing in data.npz"
        mask = np.isin(eid_all, id_arr)
        for k in ("obs", "next_obs", "action", "reward", "terminated", "truncated", "episode_id", "step_in_episode"):
            out[k] = dz[k][mask]
    with np.load(DATASET_DIR / "labels.npz") as lz:
        lmask = np.isin(lz_episode_ids_cached(), id_arr)
        for k in lz.files:
            out[k] = lz[k][lmask]
    return out


_EID_CACHE: np.ndarray | None = None


def lz_episode_ids_cached() -> np.ndarray:
    global _EID_CACHE
    if _EID_CACHE is None:
        with np.load(DATASET_DIR / "labels.npz") as lz:
            # labels.npz stores labels row-aligned with data.npz; verify via separate count
            n_labels = lz["ball_x_64"].shape[0]
        with np.load(DATASET_DIR / "data.npz") as dz:
            eid_all = dz["episode_id"]
            assert eid_all.shape[0] == n_labels
            _EID_CACHE = eid_all.copy()
    return _EID_CACHE


def make_targets(rows: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    y: dict[str, np.ndarray] = {}
    for name, col in TARGET_LABEL_COL.items():
        y[name] = rows[col].astype(np.float32)
    y["separation_y"] = np.abs(rows["ball_y_64"] - rows["our_paddle_y_64"]).astype(np.float32)
    y["ball_present"] = np.where(rows["ball_present"], 1.0, -1.0).astype(np.float32)
    return y


def target_mask(rows: dict[str, np.ndarray], target: str) -> np.ndarray:
    if target in BALL_POS_TARGETS or target == "separation_y":
        return rows["ball_present"].astype(bool)
    return np.ones(len(rows["obs"]), dtype=bool)


def build_encoders(device: str, lens: SensoryLensEncoder) -> dict:
    encs: dict = {
        "A_16": RawPixelsEncoder("A_16", device=device),
        "A_32": RawPixelsEncoder("A_32", device=device),
        "B_f": SensoryLensEncoder("B_f", device=device),
        "B_z": SensoryLensEncoder("B_z", device=device),
        "B_k": SensoryLensEncoder("B_k", device=device),
    }
    for name in ("B_f", "B_z", "B_k"):
        encs[name].load_state_dict(lens.state_dict())
    return encs


def encode_split_by_episode(rows: dict[str, np.ndarray], enc, batch_size: int = 256) -> np.ndarray:
    obs = rows["obs"]
    eid = rows["episode_id"]
    out = np.empty((obs.shape[0], enc.state_dim), dtype=np.float32)
    pos = 0
    n = obs.shape[0]
    while pos < n:
        ep = eid[pos]
        end = pos
        while end < n and eid[end] == ep:
            end += 1
        out[pos:end] = enc.encode_episode(obs[pos:end], batch_size=batch_size)
        pos = end
    return out


def macro_f1_from_pm1(true_pm1: np.ndarray, pred_pm1: np.ndarray) -> tuple[float, float]:
    pred_cls = (pred_pm1 > 0).astype(np.int64)
    true_cls = (true_pm1 > 0).astype(np.int64)
    acc = float((pred_cls == true_cls).mean())
    f1s = []
    for c in (0, 1):
        tp = float(((pred_cls == c) & (true_cls == c)).sum())
        fp = float(((pred_cls == c) & (true_cls != c)).sum())
        fn = float(((pred_cls != c) & (true_cls == c)).sum())
        denom = 2 * tp + fp + fn
        f1s.append(2 * tp / denom if denom > 0 else 0.0)
    return acc, float(np.mean(f1s))


def stage_fit_select(device: str) -> None:
    manifest, splits, val_rep = load_manifest_and_splits()
    assert sha256_file(DATASET_DIR / "data.npz") == manifest["data_npz_sha256"]
    assert sha256_file(DATASET_DIR / "labels.npz") == manifest["labels_npz_sha256"]
    assert git_tree_clean(), "Working tree must be clean at fit-select so code commit is exact. Commit code & tests first."

    t0 = time.perf_counter()
    print("[fit-select] Loading Train and Validation rows only (Test untouched)...", flush=True)
    train_rows = load_split_rows(splits["train"])
    val_rows = load_split_rows(splits["validation"])

    # Fit stock SensoryLens on first 2,000 Train transitions (observation-derived gray_u8 only)
    n_warm = 2000
    w_obs = train_rows["obs"][:n_warm]
    w_nobs = train_rows["next_obs"][:n_warm]
    gray_t = gray_to_uint8(rgb_to_gray(w_obs, device=device)).cpu().numpy()
    gray_next = gray_to_uint8(rgb_to_gray(w_nobs, device=device)).cpu().numpy()

    lens_enc = SensoryLensEncoder("B_f", device=device)
    lens_enc.fit_on_transition_grays(
        gray_t, train_rows["action"][:n_warm], train_rows["reward"][:n_warm],
        gray_next, train_rows["terminated"][:n_warm], train_rows["truncated"][:n_warm],
        max_steps=n_warm,
    )
    del w_obs, w_nobs, gray_t, gray_next
    lens_sha = lens_enc.lens_sha256()
    print(f"[fit-select] Lens frozen on 2,000 train transitions. lens_sha256={lens_sha}", flush=True)

    lens_path = WORK_DIR / "p1_1_frozen_lens.pt"
    torch.save(lens_enc.state_dict(), lens_path)

    encs = build_encoders(device, lens_enc)
    y_tr = make_targets(train_rows)
    y_va = make_targets(val_rows)

    # Train target std for normalized error metrics (train-only statistic)
    train_target_std = {t: float(y_tr[t][target_mask(train_rows, t)].std()) for t in REG_TARGETS}

    # Train constant-mean baseline MAE reference (for interpretability of task difficulty)
    train_mean = {t: float(y_tr[t][target_mask(train_rows, t)].mean()) for t in REG_TARGETS}

    train_feats: dict[str, np.ndarray] = {}
    val_feats: dict[str, np.ndarray] = {}
    latency_stats: dict = {}
    peak_gpu_mb = 0.0

    for m in METHODS:
        torch.cuda.reset_peak_memory_stats(device)
        train_feats[m] = encode_split_by_episode(train_rows, encs[m])
        val_feats[m] = encode_split_by_episode(val_rows, encs[m])
        peak_gpu_mb = max(peak_gpu_mb, torch.cuda.max_memory_allocated(device) / (1024 ** 2))

        # Sequential online process() latency benchmark on 5,000 train frames (never test frames)
        lat_rows = int(min(5000, len(train_rows["obs"])))
        sample_idx = np.linspace(0, len(train_rows["obs"]) - 1, lat_rows, dtype=np.int64)
        # Warmup 200 calls
        n_avail = len(train_rows["obs"])
        for j in range(min(200, n_avail)):
            encs[m].process(train_rows["obs"][j % n_avail], history=None)
        times = []
        for idx in sample_idx:
            idx = int(idx)
            # Build causal episode history within the episode
            ep = train_rows["episode_id"][idx]
            start = idx
            while start > 0 and train_rows["episode_id"][start - 1] == ep and idx - start < 4:
                start -= 1
            hist = train_rows["obs"][start:idx] if m in ("B_z", "B_k") else None
            t_a = time.perf_counter()
            _ = encs[m].process(train_rows["obs"][idx], history=hist)
            times.append((time.perf_counter() - t_a) * 1000.0)
        times_arr = np.sort(np.asarray(times))
        latency_stats[m] = {
            "state_dim": int(encs[m].state_dim),
            "bytes_per_state_float32": int(encs[m].state_dim * 4),
            "process_median_ms": float(np.median(times_arr)),
            "process_p95_ms": float(np.percentile(times_arr, 95)),
            "process_mean_ms": float(times_arr.mean()),
            "process_throughput_states_per_sec": float(1000.0 / times_arr.mean()),
        }
        print(f"[fit-select] Encoded {m}: dim={encs[m].state_dim}, median online process={latency_stats[m]['process_median_ms']:.3f} ms", flush=True)

    # Probe fitting & validation lambda selection
    probe_blobs: dict[str, dict] = {}
    val_metrics: dict = {}
    for m in METHODS:
        probe_blobs[m] = {}
        val_metrics[m] = {}
        x_tr = train_feats[m]
        x_va = val_feats[m]
        for pk in PROBE_KINDS:
            kind = "linear" if pk == "linear" else "rff"
            h_units = 512 if pk == "rff_512" else 128
            probe_blobs[m][pk] = {}
            val_metrics[m][pk] = {}
            targets_here = list(REG_TARGETS) + ["ball_present"]
            for tgt in targets_here:
                m_tr = target_mask(train_rows, tgt)
                m_va = target_mask(val_rows, tgt)
                # Constant-mean reference for regression
                const_pred = np.full(m_va.sum(), train_mean.get(tgt, 0.0), dtype=np.float32) if tgt in REG_TARGETS else None

                candidates = []
                best_lambda = None
                best_score = None
                best_probe = None
                for lam in LAMBDA_GRID:
                    p = ClosedFormRidgeProbe(kind=kind, hidden_units=h_units, seed=RFF_SEED, lambda_rel=lam, device=device)
                    p.fit(x_tr[m_tr], y_tr[tgt][m_tr])
                    pred_va = p.predict(x_va[m_va]).squeeze(-1).cpu().numpy()
                    if tgt in REG_TARGETS:
                        score = float(np.abs(pred_va - y_va[tgt][m_va]).mean())  # validation MAE selection
                    else:
                        score = -float(((pred_va > 0) == (y_va[tgt][m_va] > 0)).mean())  # -accuracy (maximize accuracy)
                    candidates.append({"lambda_rel": lam, "val_score_raw": -score if tgt == "ball_present" else score, "score_for_selection": score})
                    if best_score is None or score < best_score - 1e-12:
                        best_score = score
                        best_lambda = lam
                        best_probe = p

                probe_blobs[m][pk][tgt] = best_probe.state_dict()
                pred_best = best_probe.predict(x_va[m_va]).squeeze(-1).cpu().numpy()
                if tgt in REG_TARGETS:
                    mae = float(np.abs(pred_best - y_va[tgt][m_va]).mean())
                    rmse = float(np.sqrt(np.mean((pred_best - y_va[tgt][m_va]) ** 2)))
                    r2 = float(1.0 - np.sum((pred_best - y_va[tgt][m_va]) ** 2) / np.sum((y_va[tgt][m_va] - y_va[tgt][m_va].mean()) ** 2))
                    baseline_mae = float(np.abs(train_mean[tgt] - y_va[tgt][m_va]).mean())
                    val_metrics[m][pk][tgt] = {"mae": mae, "rmse": rmse, "r2": r2, "train_mean_baseline_mae": baseline_mae, "n_val_eval": int(m_va.sum())}
                else:
                    acc, mf1 = macro_f1_from_pm1(y_va[tgt][m_va], pred_best)
                    val_metrics[m][pk][tgt] = {"accuracy": acc, "macro_f1": mf1, "n_val_eval": int(m_va.sum())}
                val_metrics[m][pk][tgt]["selected_lambda_rel"] = best_lambda
                val_metrics[m][pk][tgt]["head_param_count"] = int(best_probe.head_param_count)
                val_metrics[m][pk][tgt]["lambda_grid_validation"] = [{k: v for k, v in c.items() if k != "score_for_selection"} for c in candidates]
        del train_feats[m], val_feats[m]
    del train_feats, val_feats

    probes_path = WORK_DIR / "p1_1_frozen_probes.pt"
    torch.save(probe_blobs, probes_path)

    frozen_cfg = {
        "experiment": "P1.1 — Raw Pixels vs Existing Sensory Lens",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit_at_fit_select": git_head(),
        "dataset": {
            "data_npz_sha256": manifest["data_npz_sha256"],
            "labels_npz_sha256": manifest["labels_npz_sha256"],
            "splits_json_sha256": manifest["splits_json_sha256"],
            "split_episode_counts": manifest["split_episode_counts"],
            "split_env_seed_ranges": manifest["split_env_seed_ranges"],
            "train_episode_counts": {sp: int(len(splits[sp])) for sp in ("train", "validation", "test")},
        },
        "lens": {
            "lens_sha256": lens_sha,
            "fit_split": "train only (first 2,000 transitions in ascending episode_id order)",
            "lens_warmup_steps": n_warm,
            "lens_cfg": lens_enc.lens_cfg,
            "lens_state_file": str(lens_path.relative_to(REPO_ROOT)),
            "lens_state_file_sha256": sha256_file(lens_path),
        },
        "probes": {
            "probe_weights_file": str(probes_path.relative_to(REPO_ROOT)),
            "probe_weights_file_sha256": sha256_file(probes_path),
            "kinds": list(PROBE_KINDS),
            "primary_probes": ["linear", "rff_512"],
            "capacity_sensitivity_probe": "rff_128",
            "lambda_rel_grid": list(LAMBDA_GRID),
            "lambda_rule": "alpha = lambda_rel * N_train; ridge penalties on train-standardized features with unpenalized target-mean intercept",
            "validation_selection_metric": "lowest validation MAE for position/separation targets; highest validation accuracy for ball_present classification",
            "fit_rows": "train split only (selected lambda NOT refitted on train+val)",
            "rff_seed": RFF_SEED,
            "rff_hidden_units": {"rff_512": 512, "rff_128": 128},
            "feature_standardization": "fitted on train features only (and on train RFF activations inside RFF design? NO: input standardization is train-only; ridge operates directly on relu(x_std @ W_r + b_r) with unpenalized y_mean centering)",
            "train_target_std": train_target_std,
            "train_target_mean": train_mean,
            "oracle_note": "For P1.1 current position given its own ground truth, oracle identity has trivially zero error; reported as trivial identity upper bound only.",
        },
        "evaluation_targets": {
            "position_primary": list(ALL_POS_TARGETS),
            "separation_target": "separation_y = |ball_y_64 - our_paddle_y_64| evaluated on ball_present frames",
            "ball_present_target": "classification accuracy and macro-F1 on all test frames",
            "position_frame_mask": "ball_x, ball_y, separation_y on ball_present==True; paddle positions on all frames",
            "normalized_error": "NRMSE = RMSE / train_target_std (train-only std)",
        },
        "acceptance": {
            "tau_pos_px": TAU_POS,
            "h1_primary_comparison": "B_f (256-d) vs A_32 (1024-d) non-inferiority on position MAEs and B_f vs A_16 (256-d) non-inferiority; paired 95% episode-cluster bootstrap CIs",
            "h1_decision_rules": (
                "For each primary probe kind (linear, rff_512) independently: Supported iff all 4 position MAE paired CI95 upper bounds "
                "for (B_f - A_32) and (B_f - A_16) are < tau_pos=2.0 px. Falsified iff the mean-position MAE paired difference (B_f - A_16) has "
                "CI95 lower bound > tau_pos OR all 4 individual position differences vs A_16 have CI95 lower bounds > tau_pos. "
                "Partially supported / trade-off iff non-inferiority fails on >=1 target (point diff >= tau_pos or mixed per-target results) "
                "without satisfying Falsified. Inconclusive iff all failing non-inferiority CIs straddle tau_pos without clear point excess "
                "above tau_pos and no trade-off pattern."
            ),
        },
        "bootstrap": {"resamples": BOOTSTRAP_RESAMPLES, "seed": BOOTSTRAP_SEED, "unit": "whole held-out test episode (cluster bootstrap, paired across methods on identical resampled episode indices)"},
        "latency_and_cost_train_only": latency_stats,
        "peak_gpu_memory_mb_during_fit_encode": float(peak_gpu_mb),
        "validation_metrics": val_metrics,
        "elapsed_fit_select_seconds": float(time.perf_counter() - t0),
    }
    FROZEN_JSON.write_text(json.dumps(frozen_cfg, indent=2), encoding="utf-8")
    print(f"[fit-select] Wrote frozen config to {FROZEN_JSON}. Commit & push it before running --stage evaluate-test.", flush=True)


def episode_bootstrap_ci(paired_stats: dict[str, np.ndarray], n_resamples: int, seed: int) -> dict:
    """Compute paired episode-cluster bootstrap CI for MAE difference between two estimators.

    paired_stats provides per-episode error sums and frame counts for two estimators:
      se1, c1, se2, c2 arrays of shape (n_episodes,).
    Resamples whole episode indices with replacement and forms (MAE1(b) - MAE2(b)).
    """
    n_ep = paired_stats["se1"].shape[0]
    rng = np.random.Generator(np.random.PCG64(seed))
    # Draw counts of each episode per bootstrap sample: (n_resamples, n_ep)
    idx = rng.integers(0, n_ep, size=(n_resamples, n_ep))
    cnt1 = paired_stats["c1"][idx].sum(axis=1)
    cnt2 = paired_stats["c2"][idx].sum(axis=1)
    mae1 = paired_stats["se1"][idx].sum(axis=1) / np.maximum(cnt1, 1)
    mae2 = paired_stats["se2"][idx].sum(axis=1) / np.maximum(cnt2, 1)
    diff = mae1 - mae2
    lo, hi = np.percentile(diff, [2.5, 97.5])
    return {
        "mean_diff": float(np.mean(diff)),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "p_gt_tau_pos": float(np.mean(diff > TAU_POS)),
        "p_lt_neg_tau_pos": float(np.mean(diff < -TAU_POS)),
    }


def bootstrap_mae_self_ci(se: np.ndarray, c: np.ndarray, n_resamples: int, seed: int) -> dict:
    n_ep = se.shape[0]
    rng = np.random.Generator(np.random.PCG64(seed))
    idx = rng.integers(0, n_ep, size=(n_resamples, n_ep))
    mae = se[idx].sum(axis=1) / np.maximum(c[idx].sum(axis=1), 1)
    lo, hi = np.percentile(mae, [2.5, 97.5])
    return {"ci95_low": float(lo), "ci95_high": float(hi), "mean_boot": float(mae.mean())}


def stage_evaluate_test(device: str) -> None:
    # 1. Hard anti-self-deception gates before touching Test
    if not FROZEN_JSON.is_file():
        raise RuntimeError("Frozen config missing. Run fit-select and commit first.")
    if not git_tree_clean():
        raise RuntimeError("Working tree dirty. Commit frozen config before running evaluate-test.")
    # Verify frozen config is tracked in git and matches committed version
    tracked_diff = subprocess.run(["git", "diff", "HEAD", "--", str(FROZEN_JSON.relative_to(REPO_ROOT))], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout
    untracked = subprocess.run(["git", "ls-files", "--error-unmatch", str(FROZEN_JSON.relative_to(REPO_ROOT))], cwd=REPO_ROOT, capture_output=True, text=True)
    if untracked.returncode != 0 or tracked_diff.strip() != "":
        raise RuntimeError("Frozen config is not committed to git or was modified after commit. Refusing to evaluate on test.")

    frozen = json.loads(FROZEN_JSON.read_text(encoding="utf-8"))
    manifest, splits, val_rep = load_manifest_and_splits()
    assert sha256_file(DATASET_DIR / "data.npz") == frozen["dataset"]["data_npz_sha256"] == manifest["data_npz_sha256"]
    assert sha256_file(DATASET_DIR / "labels.npz") == frozen["dataset"]["labels_npz_sha256"] == manifest["labels_npz_sha256"]
    lens_path = REPO_ROOT / frozen["lens"]["lens_state_file"]
    probes_path = REPO_ROOT / frozen["probes"]["probe_weights_file"]
    assert sha256_file(lens_path) == frozen["lens"]["lens_state_file_sha256"]
    assert sha256_file(probes_path) == frozen["probes"]["probe_weights_file_sha256"]
    assert (torch.cuda.max_memory_allocated(device) if torch.cuda.is_available() else 0) is not None

    lens_sd = torch.load(lens_path, map_location=device, weights_only=True)
    probe_sd = torch.load(probes_path, map_location=device, weights_only=True)
    lens_enc = SensoryLensEncoder("B_f", device=device)
    lens_enc.load_state_dict(lens_sd)
    assert lens_enc.lens_sha256() == frozen["lens"]["lens_sha256"], "Lens hash changed since freeze!"

    # NOW and only now load Test observations & labels
    t_eval0 = time.perf_counter()
    print(f"[evaluate-test] Frozen gates passed (HEAD={git_head()}). Loading held-out Test split (36 episodes)...", flush=True)
    test_rows = load_split_rows(splits["test"])
    y_te = make_targets(test_rows)
    eids_unique = sorted(set(int(x) for x in test_rows["episode_id"]))
    n_test_episodes = len(eids_unique)
    assert n_test_episodes == int(frozen["dataset"]["split_episode_counts"]["test"])
    encs = build_encoders(device, lens_enc)

    results: dict = {
        "frozen_config_sha256": hashlib.sha256(FROZEN_JSON.read_bytes()).hexdigest(),
        "git_commit_at_test_eval": git_head(),
        "lens_sha256": lens_enc.lens_sha256(),
        "methods": {},
        "trivial_oracle_identity_note": frozen["probes"]["oracle_note"],
    }

    # Store predictions for plots (only small deterministic subsample saved to npz for figures)
    fig_sample_episodes = eids_unique[:4]
    plot_data: dict[str, np.ndarray] = {}
    ep_metric_rows: list[dict] = []

    for m in METHODS:
        feats = encode_split_by_episode(test_rows, encs[m])
        results["methods"][m] = {}
        m_tr_std = frozen["probes"]["train_target_std"]

        for pk in PROBE_KINDS:
            results["methods"][m][pk] = {"targets": {}}
            targets_out = results["methods"][m][pk]["targets"]
            for tgt in list(REG_TARGETS) + ["ball_present"]:
                m_te = target_mask(test_rows, tgt)
                p = ClosedFormRidgeProbe(device=device)
                p.load_state_dict(probe_sd[m][pk][tgt])
                pred = p.predict(feats[m_te]).squeeze(-1).cpu().numpy()
                truth = y_te[tgt][m_te]
                ep_sub = test_rows["episode_id"][m_te]

                if tgt in REG_TARGETS:
                    mae = float(np.abs(pred - truth).mean())
                    rmse = float(np.sqrt(np.mean((pred - truth) ** 2)))
                    r2 = float(1.0 - np.sum((pred - truth) ** 2) / np.sum((truth - truth.mean()) ** 2))
                    # Per-episode sufficient statistics for cluster bootstrap (aligned with eids_unique)
                    se_vec = np.zeros(len(eids_unique), dtype=np.float64)
                    sq_vec = np.zeros(len(eids_unique), dtype=np.float64)
                    cnt_vec = np.zeros(len(eids_unique), dtype=np.float64)
                    for i_e, ep in enumerate(eids_unique):
                        mm = ep_sub == ep
                        se_vec[i_e] = np.abs(pred[mm] - truth[mm]).sum()
                        sq_vec[i_e] = ((pred[mm] - truth[mm]) ** 2).sum()
                        cnt_vec[i_e] = max(int(mm.sum()), 1)
                    self_ci = bootstrap_mae_self_ci(se_vec, cnt_vec, BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED)
                    tgt_stats = {
                        "mae": mae, "mae_ci95": [self_ci["ci95_low"], self_ci["ci95_high"]],
                        "rmse": rmse, "nrmse_train_std": rmse / float(m_tr_std[tgt]),
                        "r2": r2, "n_test_eval": int(m_te.sum()),
                        "per_ep_mae_mean": float(np.mean([se_vec[i] / max(cnt_vec[i], 1) for i in range(len(eids_unique))])),
                        "selected_lambda_rel": frozen["validation_metrics"][m][pk][tgt]["selected_lambda_rel"],
                        "head_param_count": p.head_param_count,
                        "_se_vec": se_vec, "_cnt_vec": cnt_vec,
                    }
                    if tgt == "separation_y":
                        tgt_stats["relative_sep_error"] = float(np.abs(pred - truth).mean() / truth.mean())
                else:
                    acc, mf1 = macro_f1_from_pm1(truth, pred)
                    ep_acc = np.zeros(len(eids_unique), dtype=np.float64)
                    cnt_vec = np.zeros(len(eids_unique), dtype=np.float64)
                    correct = ((pred > 0) == (truth > 0)).astype(np.float64)
                    for i_e, ep in enumerate(eids_unique):
                        mm = ep_sub == ep
                        ep_acc[i_e] = correct[mm].sum()
                        cnt_vec[i_e] = max(int(mm.sum()), 1)
                    acc_ci = bootstrap_mae_self_ci(ep_acc, cnt_vec, BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED)
                    tgt_stats = {
                        "accuracy": acc, "accuracy_ci95": [acc_ci["ci95_low"], acc_ci["ci95_high"]],
                        "macro_f1": mf1, "n_test_eval": int(m_te.sum()),
                        "selected_lambda_rel": frozen["validation_metrics"][m][pk][tgt]["selected_lambda_rel"],
                        "head_param_count": p.head_param_count,
                        "_se_vec": ep_acc, "_cnt_vec": cnt_vec,
                    }
                targets_out[tgt] = tgt_stats

            # Combined mean position MAE across 4 position targets (computed per episode on shared eval frames where possible)
            # For paired per-episode pooled error sums across the 4 position MAEs: average of per-target MAE vectors per episode
            per_ep_maes = []
            for t in ALL_POS_TARGETS:
                tv = targets_out[t]
                per_ep_maes.append(tv["_se_vec"] / np.maximum(tv["_cnt_vec"], 1.0))
            per_ep_mean_pos = np.mean(per_ep_maes, axis=0)
            # Cluster bootstrap on per-episode mean position MAE (macro over episodes)
            rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
            idx = rng.integers(0, len(eids_unique), size=(BOOTSTRAP_RESAMPLES, len(eids_unique)))
            boots = per_ep_mean_pos[idx].mean(axis=1)
            pos_mae_pooled = float(np.mean([targets_out[t]["mae"] for t in ALL_POS_TARGETS]))
            results["methods"][m][pk]["mean_position_mae_macro_ep"] = float(per_ep_mean_pos.mean())
            results["methods"][m][pk]["mean_position_mae_macro_ep_ci95"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
            results["methods"][m][pk]["mean_position_mae_equal_target_avg"] = pos_mae_pooled

            for tgt in list(REG_TARGETS) + ["ball_present"]:
                row = {k: v for k, v in targets_out[tgt].items() if not k.startswith("_")}
                row.update({"method": m, "probe": pk, "target": tgt})
                ep_metric_rows.append(row)
        del feats

    # Paired comparisons for H1 and secondary questions (on identical resampled episode clusters)
    paired_results: dict = {}
    for pk in PROBE_KINDS:
        paired_results[pk] = {}
        pairs = [("B_f", "A_32"), ("B_f", "A_16"), ("B_z", "A_32"), ("B_z", "B_f")]
        for m1, m2 in pairs:
            key = f"{m1}_minus_{m2}"
            paired_results[pk][key] = {}
            for tgt in ALL_POS_TARGETS + ("separation_y",):
                t1 = results["methods"][m1][pk]["targets"][tgt]
                t2 = results["methods"][m2][pk]["targets"][tgt]
                stats = {"se1": t1["_se_vec"], "c1": t1["_cnt_vec"], "se2": t2["_se_vec"], "c2": t2["_cnt_vec"]}
                paired_results[pk][key][tgt] = episode_bootstrap_ci(stats, BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED)

    # Pre-registered H1 verdict per exact protocol criteria (linear probe primary, rff_512 co-primary)
    h1_verdicts = {}
    for pk in ("linear", "rff_512"):
        pos_diffs_a32 = [paired_results[pk]["B_f_minus_A_32"][t] for t in ALL_POS_TARGETS]
        pos_diffs_a16 = [paired_results[pk]["B_f_minus_A_16"][t] for t in ALL_POS_TARGETS]
        dim_reduced_vs_a32 = True  # 256 < 1024
        noninf_a32_all = all(d["ci95_high"] < TAU_POS for d in pos_diffs_a32)
        noninf_a16_all = all(d["ci95_high"] < TAU_POS for d in pos_diffs_a16)

        # Mean-position macro-episode paired bootstrap difference B_f vs A_16 for Falsified rule
        rng_v = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED + 17))
        idx_v = rng_v.integers(0, n_test_episodes, size=(BOOTSTRAP_RESAMPLES, n_test_episodes))
        per_ep_m1 = np.mean([results["methods"]["B_f"][pk]["targets"][t]["_se_vec"] / np.maximum(results["methods"]["B_f"][pk]["targets"][t]["_cnt_vec"], 1.0) for t in ALL_POS_TARGETS], axis=0)
        per_ep_m2 = np.mean([results["methods"]["A_16"][pk]["targets"][t]["_se_vec"] / np.maximum(results["methods"]["A_16"][pk]["targets"][t]["_cnt_vec"], 1.0) for t in ALL_POS_TARGETS], axis=0)
        diff_mean_pos = per_ep_m1[idx_v].mean(axis=1) - per_ep_m2[idx_v].mean(axis=1)
        mean_pos_lo = float(np.percentile(diff_mean_pos, 2.5))
        all_4_ind_above = all(d["ci95_low"] > TAU_POS for d in pos_diffs_a16)
        mean_pos_above = mean_pos_lo > TAU_POS

        if dim_reduced_vs_a32 and noninf_a32_all and noninf_a16_all:
            verdict = "Supported"
        elif mean_pos_above or all_4_ind_above:
            verdict = "Falsified"
        else:
            failed_both = [d for d in pos_diffs_a32 if d["ci95_high"] >= TAU_POS] + [d for d in pos_diffs_a16 if d["ci95_high"] >= TAU_POS]
            any_point_above_tau = any(d["mean_diff"] >= TAU_POS for d in failed_both)
            if failed_both and any_point_above_tau:
                verdict = "Partially supported / trade-off"
            elif failed_both and all(d["ci95_low"] < TAU_POS for d in failed_both):
                verdict = "Inconclusive (CIs straddle tolerance boundary)"
            else:
                verdict = "Inconclusive / mixed"
        h1_verdicts[pk] = {
            "verdict": verdict,
            "noninferior_vs_A32_on_all_4_positions": noninf_a32_all,
            "noninferior_vs_A16_on_all_4_positions": noninf_a16_all,
            "per_target_vs_A32_upper_CI95": {t: paired_results[pk]["B_f_minus_A_32"][t]["ci95_high"] for t in ALL_POS_TARGETS},
            "per_target_vs_A16_upper_CI95": {t: paired_results[pk]["B_f_minus_A_16"][t]["ci95_high"] for t in ALL_POS_TARGETS},
        }
    results["h1_verdicts"] = h1_verdicts

    # Strip private arrays for JSON serialization
    clean_methods = json.loads(json.dumps(results["methods"], default=lambda o: o.tolist() if isinstance(o, np.ndarray) else None))
    for m in clean_methods:
        for pk in clean_methods[m]:
            if isinstance(clean_methods[m][pk], dict) and "targets" in clean_methods[m][pk]:
                for tgt in clean_methods[m][pk]["targets"]:
                    clean_methods[m][pk]["targets"][tgt] = {k: v for k, v in clean_methods[m][pk]["targets"][tgt].items() if not k.startswith("_")}
    out_summary = {k: v for k, v in results.items() if k != "methods"}
    out_summary["methods"] = clean_methods
    out_summary["paired_comparisons"] = paired_results
    out_summary["elapsed_test_eval_seconds"] = float(time.perf_counter() - t_eval0)
    (WORK_DIR / "p1_1_test_results.json").write_text(json.dumps(out_summary, indent=2), encoding="utf-8")

    fieldnames_csv = sorted({k for r in ep_metric_rows for k in r.keys()})
    with open(WORK_DIR / "p1_1_test_target_metrics.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames_csv)
        writer.writeheader()
        for r in ep_metric_rows:
            f_r = {k: r.get(k, "") for k in fieldnames_csv}
            for k, v in f_r.items():
                if isinstance(v, list):
                    f_r[k] = json.dumps(v)
            writer.writerow(f_r)

    # Also write compact CSV for reports/tables (tracked in git, tiny)
    tables_dir = REPO_ROOT / "docs" / "research" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    rows_for_table = []
    for m in METHODS:
        for pk in PROBE_KINDS:
            row = {"method": m, "probe": pk, "state_dim": int(encs[m].state_dim)}
            for t in REG_TARGETS:
                tt = results["methods"][m][pk]["targets"][t]
                row[f"{t}_mae"] = round(tt["mae"], 4)
                row[f"{t}_rmse"] = round(tt["rmse"], 4)
                row[f"{t}_r2"] = round(tt["r2"], 4)
                row[f"{t}_mae_ci95_lo"] = round(tt["mae_ci95"][0], 4)
                row[f"{t}_mae_ci95_hi"] = round(tt["mae_ci95"][1], 4)
            bp_s = results["methods"][m][pk]["targets"]["ball_present"]
            row["ball_present_acc"] = round(bp_s["accuracy"], 4)
            row["ball_present_macro_f1"] = round(bp_s["macro_f1"], 4)
            row["mean_pos_mae"] = round(results["methods"][m][pk]["mean_position_mae_equal_target_avg"], 4)
            row["mean_pos_mae_macro_ep"] = round(results["methods"][m][pk]["mean_position_mae_macro_ep"], 4)
            row["head_params_per_target"] = results["methods"][m][pk]["targets"]["ball_x"]["head_param_count"]
            rows_for_table.append(row)

    with open(tables_dir / "p1_1_summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows_for_table[0].keys()))
        writer.writeheader()
        writer.writerows(rows_for_table)

    # Save H1 paired bootstrap summary CSV (tracked, tiny)
    with open(tables_dir / "p1_1_paired_comparisons.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["probe", "comparison", "target", "mean_diff", "ci95_low", "ci95_high", "n_test_episodes"])
        writer.writeheader()
        for pk in PROBE_KINDS:
            for comp, tgts in paired_results[pk].items():
                for tgt, v in tgts.items():
                    writer.writerow({"probe": pk, "comparison": comp, "target": tgt, "mean_diff": round(v["mean_diff"], 5), "ci95_low": round(v["ci95_low"], 5), "ci95_high": round(v["ci95_high"], 5), "n_test_episodes": n_test_episodes})

    # Save deterministic scatter data (first 3 test episodes, in-play frames for ball_y, all for paddle_y) for parity plots
    scatter_npz = {}
    for t_name, lbl_col in (("ball_y", "ball_y_64"), ("our_paddle_y", "our_paddle_y_64")):
        m_sel = np.isin(test_rows["episode_id"], np.asarray(eids_unique[:3], dtype=np.int64))
        if t_name == "ball_y":
            m_sel &= test_rows["ball_present"].astype(bool)
        idx_pool = np.where(m_sel)[0]
        # Uniform stride subsample of up to 6,000 points from identical frame indices across methods
        take = np.linspace(0, len(idx_pool) - 1, min(6000, len(idx_pool)), dtype=np.int64)
        chosen = idx_pool[take]
        scatter_npz[f"{t_name}_true"] = y_te[t_name][chosen]
        for m in ("A_16", "B_f", "A_32"):
            feats_sub = encode_split_by_episode({"obs": test_rows["obs"][chosen], "episode_id": np.zeros(len(chosen), dtype=np.int64)}, encs[m], batch_size=512)
            # Above per-row encode_episode is fine for B_f/A (single frame), but for scatter only use A_16/B_f/A_32:
            # For B_f (single-frame) it is exact; for A_16/A_32 also exact. Never use B_z here without real history.
            p = ClosedFormRidgeProbe(device=device)
            p.load_state_dict(probe_sd[m]["linear"][t_name])
            scatter_npz[f"{t_name}_{m}_pred"] = p.predict(feats_sub).squeeze(-1).cpu().numpy()
    np.savez(WORK_DIR / "p1_1_scatter.npz", **scatter_npz)
    make_p1_1_plots(out_summary, frozen, scatter_npz)
    print(f"[evaluate-test] Done in {out_summary['elapsed_test_eval_seconds']:.1f}s. H1 verdicts: {json.dumps({k: v['verdict'] for k, v in h1_verdicts.items()})}", flush=True)


def make_p1_1_plots(summary: dict, frozen: dict, scatter_npz: dict | None = None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = REPO_ROOT / "docs" / "research" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    primary_methods = ["A_16", "B_f", "A_32"]
    secondary_methods = ["A_16", "B_f", "B_z", "A_32"]
    colors = {"A_16": "#7f8c8d", "B_f": "#d35400", "A_32": "#16a085", "B_z": "#8e44ad"}

    # Figure 1: position MAE with 95% cluster bootstrap CIs (linear and nonlinear 512 side by side)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=140, sharey=True)
    labels = ["ball_x", "ball_y", "our_paddle_y", "cpu_paddle_y"]
    x = np.arange(len(labels))
    for ax, pk, title in zip(axes, ["linear", "rff_512"], ["Linear ridge probe (primary)", "Nonlinear random-ReLU ridge probe (H=512, co-primary)"]):
        width = 0.18
        for j, m in enumerate(secondary_methods):
            maes = [summary["methods"][m][pk]["targets"][t]["mae"] for t in labels]
            los = [maes[i] - summary["methods"][m][pk]["targets"][t]["mae_ci95"][0] for i, t in enumerate(labels)]
            his = [summary["methods"][m][pk]["targets"][t]["mae_ci95"][1] - maes[i] for i, t in enumerate(labels)]
            ax.bar(x + (j - 1.5) * width, maes, width, yerr=[los, his], capsize=3, label=f"{m} (d={summary['methods'][m][pk]['targets']['ball_x']['head_param_count']-1})", color=colors[m], alpha=0.92)
        ax.axhline(TAU_POS, color="#c0392b", linestyle="--", linewidth=1.2, label="Non-inferiority margin τ_pos = 2.0 px (for diffs)")
        ax.set_xticks(x)
        ax.set_xticklabels(["Ball x\n(in-play)", "Ball y\n(in-play)", "Our paddle y\n(all frames)", "CPU paddle y\n(all frames)"])
        ax.set_ylabel("Held-out test MAE (64×64 pixels, lower is better)" if pk == "linear" else "")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8, loc="upper right")
    fig.suptitle("Experiment P1.1 — Held-out test position estimation error (error bars: 95% episode-cluster bootstrap CIs over 36 unseen episodes)", fontsize=11)
    fig.tight_layout()
    fig.savefig(fig_dir / "p1_1_position_mae.png")
    plt.close(fig)

    # Figure 2: Dimensionality & latency vs mean position MAE trade-off
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6), dpi=140)
    for m in secondary_methods:
        for pk, marker in [("linear", "o"), ("rff_512", "s")]:
            d = summary["methods"][m][pk]["targets"]["ball_x"]["head_param_count"] - 1
            mae = summary["methods"][m][pk]["mean_position_mae_equal_target_avg"]
            ax1.scatter([d], [mae], marker=marker, s=60, color=colors[m], label=f"{m} ({pk})" if pk == "linear" else f"{m} (nonlinear)")
    ax1.set_xscale("log")
    ax1.set_xticks([256, 512, 1024])
    ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.set_xlabel("Representation dimensionality (log scale)")
    ax1.set_ylabel("Mean position MAE across 4 targets (64×64 px)")
    ax1.set_title("Error vs representation size")
    ax1.grid(alpha=0.3)
    # Deduplicate legend labels
    handles, lbls = ax1.get_legend_handles_labels()
    uniq = dict(zip(lbls, handles))
    ax1.legend(uniq.values(), uniq.keys(), fontsize=8)

    names = secondary_methods
    med = [frozen["latency_and_cost_train_only"][m]["process_median_ms"] for m in names]
    p95 = [frozen["latency_and_cost_train_only"][m]["process_p95_ms"] for m in names]
    xb = np.arange(len(names))
    ax2.bar(xb - 0.18, med, 0.36, label="median ms/step", color="#2980b9")
    ax2.bar(xb + 0.18, p95, 0.36, label="p95 ms/step", color="#e67e22")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(names)
    ax2.set_ylabel("Sequential process() latency (ms)")
    ax2.set_title("Online perception latency (measured on Train stream)")
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "p1_1_dimension_latency_tradeoff.png")
    plt.close(fig)

    # Figure 3: ball_present classification accuracy comparison
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=140)
    w = 0.35
    acc_lin = [summary["methods"][m]["linear"]["targets"]["ball_present"]["accuracy"] * 100 for m in secondary_methods]
    acc_nl = [summary["methods"][m]["rff_512"]["targets"]["ball_present"]["accuracy"] * 100 for m in secondary_methods]
    ax.bar(xb - w / 2, acc_lin, w, label="Linear probe", color="#2980b9")
    ax.bar(xb + w / 2, acc_nl, w, label="Nonlinear probe (H=512)", color="#c0392b")
    ax.set_xticks(xb)
    ax.set_xticklabels(names)
    ax.set_ylabel("Ball present classification accuracy (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Ball presence detection on held-out test episodes (all frames, chance = base rate)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "p1_1_ball_present_accuracy.png")
    plt.close(fig)

    if scatter_npz is not None:
        fig, axes = plt.subplots(2, 3, figsize=(13, 8.4), dpi=130)
        for r_i, (t_name, t_lbl) in enumerate((("ball_y", "True ball y (64px)"), ("our_paddle_y", "True our paddle y (64px)"))):
            tv = scatter_npz[f"{t_name}_true"]
            for c_i, m in enumerate(("A_16", "B_f", "A_32")):
                ax = axes[r_i, c_i]
                pv = scatter_npz[f"{t_name}_{m}_pred"]
                mae = float(np.abs(pv - tv).mean())
                ax.scatter(tv, pv, s=3, alpha=0.18, color=colors[m])
                ax.plot([tv.min(), tv.max()], [tv.min(), tv.max()], color="black", linestyle="--", linewidth=1)
                ax.set_xlabel(t_lbl)
                ax.set_ylabel(f"Predicted {t_name} (64px)")
                ax.set_title(f"{m} linear probe — subset MAE = {mae:.2f} px")
                ax.grid(alpha=0.2)
        fig.suptitle("Held-out test predicted vs ground-truth positions on first 3 test episodes (subsampled identically across methods)", fontsize=11)
        fig.tight_layout()
        fig.savefig(fig_dir / "p1_1_scatter_parity.png")
        plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["fit-select", "evaluate-test"], required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    if args.stage == "fit-select":
        stage_fit_select(args.device)
    else:
        stage_evaluate_test(args.device)


if __name__ == "__main__":
    main()
