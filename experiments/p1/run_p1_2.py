"""Experiment P1.2: Spatial Organization and Pooling (H2).

Methods (all on identical frozen lens F and identical Train/Validation/Test split):
  Baselines: A_16 (256-d), A_32 (1024-d), B_f (256-d stock Sensory Lens)
  Method C:  C_2x2 (64-d), C_4x4_disjoint (256-d non-overlapping), C_8x8 (1024-d)
Probes:
  Primary: linear ridge, rff_512 ridge (ClosedFormRidgeProbe, exact P1.1 settings).
  Capacity sensitivity: rff_128 ridge.
  Secondary non-backprop diagnostic: knn_cos (cosine k-NN, k selected on Validation).

Two strictly separated stages:
  --stage fit-select     Touches Train and Validation ONLY. Fits lens on first 2,000 Train transitions,
                         fits C normalization on Train only, selects probe hyperparameters on Validation.
  --stage evaluate-test  Refuses to run unless P1_2_FROZEN_CONFIG.json is committed cleanly AND
                         local HEAD == origin/main (pushed freeze verified via git ls-remote).
                         Loads Test once, evaluates frozen probes once, asserts baselines match P1.1,
                         writes docs/research/tables/p1_2_test_results.json and results/p1/.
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
from perception.probes import ClosedFormRidgeProbe, CosineKNNProbe
from perception.representations import RawPixelsEncoder, SensoryLensEncoder, SpatialSensoryEncoder
from experiments.p1.run_p1_1 import make_targets, target_mask, macro_f1_from_pm1

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_DATASET_DIR = REPO_ROOT / "results" / "p1" / "dataset"
DEFAULT_WORK_DIR = REPO_ROOT / "results" / "p1"
DEFAULT_FROZEN_JSON = REPO_ROOT / "docs" / "research" / "P1_2_FROZEN_CONFIG.json"
DEFAULT_OUT_JSON = REPO_ROOT / "docs" / "research" / "tables" / "p1_2_test_results.json"
P1_1_TEST_RESULTS = REPO_ROOT / "results" / "p1" / "p1_1_test_results.json"
METHODS = ("A_16", "A_32", "B_f", "C_2x2", "C_4x4_disjoint", "C_8x8")
C_METHODS = ("C_2x2", "C_4x4_disjoint", "C_8x8")
PRIMARY_POSITION_TARGETS = ("ball_x", "ball_y", "our_paddle_y")
REG_TARGETS = ("ball_x", "ball_y", "our_paddle_y", "cpu_paddle_y", "separation_y")
ALL_REG_OR_CLS_TARGETS = REG_TARGETS + ("ball_present",)
PRIMARY_PROBES = ("linear", "rff_512")
ALL_PROBE_KINDS = ("linear", "rff_512", "rff_128", "knn_cos")
LAMBDA_GRID = (1e-4, 1e-3, 0.01, 0.1, 1.0, 10.0)
KNN_K_GRID = (10, 50, 200)
RFF_SEED = 20261228
TAU_POS = 2.0
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20261228


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def git_out(args: list[str], repo_root: Path = REPO_ROOT, check: bool = True) -> str:
    r = subprocess.run(["git"] + args, cwd=repo_root, capture_output=True, text=True, check=check)
    return r.stdout.strip()


def git_tree_clean(repo_root: Path = REPO_ROOT) -> bool:
    return git_out(["status", "--porcelain", "--untracked-files=all"], repo_root) == ""


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_split_rows(dataset_dir: Path, split_ids: list[int]) -> dict[str, np.ndarray]:
    """Load ONLY rows belonging to allowed episode IDs (strictly excludes other splits)."""
    id_arr = np.asarray(split_ids, dtype=np.int64)
    out: dict[str, np.ndarray] = {}
    with np.load(dataset_dir / "data.npz") as dz:
        eid_all = dz["episode_id"]
        assert np.all(np.diff(eid_all) >= 0), "episode_id must be sorted for exact mask selection"
        mask = np.isin(eid_all, id_arr)
        for k in ("obs", "next_obs", "action", "reward", "terminated", "truncated", "episode_id", "step_in_episode"):
            out[k] = dz[k][mask]
    with np.load(dataset_dir / "labels.npz") as lz:
        assert lz["ball_x_64"].shape[0] == eid_all.shape[0]
        for k in lz.files:
            out[k] = lz[k][mask]
    return out


def build_encoders(device: str, lens_state: dict) -> dict:
    encs: dict = {
        "A_16": RawPixelsEncoder("A_16", device=device),
        "A_32": RawPixelsEncoder("A_32", device=device),
        "B_f": SensoryLensEncoder("B_f", device=device),
    }
    encs["B_f"].load_state_dict(lens_state)
    for m in C_METHODS:
        e = SpatialSensoryEncoder(m, device=device)
        e.lens.load_state_dict(lens_state["lens"])
        encs[m] = e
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


# ---------------------------------------------------------------------------
# Pure decision logic (pre-declared in protocol H2 addendum; unit-tested)
# ---------------------------------------------------------------------------

def label_c4_vs_bf_for_probe(paired_cis: dict) -> str:
    """Exact per-probe label for C_4x4_disjoint vs B_f.

    paired_cis: dict target -> {"ci95_low": float, "ci95_high": float, "mean_diff": float}
                containing 'ball_x', 'ball_y', 'our_paddle_y', and '__mean_primary__'.
    """
    bx = paired_cis["ball_x"]
    by = paired_cis["ball_y"]
    pad = paired_cis["our_paddle_y"]
    mean_c = paired_cis["__mean_primary__"]
    better_x = bx["ci95_high"] < 0.0
    better_y = by["ci95_high"] < 0.0
    noninf_paddle = pad["ci95_high"] < TAU_POS
    worse_ball = (bx["ci95_low"] > TAU_POS) or (by["ci95_low"] > TAU_POS)

    if better_x and better_y and noninf_paddle:
        return "Supported"
    if (better_x or better_y) and not worse_ball:
        return "Mixed"
    if (not better_x) and (not better_y) and noninf_paddle and mean_c["ci95_low"] <= 0.0:
        return "Null"
    return "Not supported"


def compute_h2_verdict(per_probe_c4_labels: dict[str, str], c8_vs_bf_per_probe: dict[str, dict], c_linear_mean_los: dict[str, float]) -> dict:
    """Combine primary probes into overall H2 verdict per pre-declared addendum."""
    labels = [per_probe_c4_labels[pk] for pk in PRIMARY_PROBES]
    if all(lbl == "Supported" for lbl in labels):
        verdict = "Supported"
    else:
        cond_i = any(lbl in ("Supported", "Mixed") for lbl in labels) and all(lbl != "Not supported" for lbl in labels)
        cond_ii = True
        for pk in PRIMARY_PROBES:
            c8 = c8_vs_bf_per_probe[pk]
            if not (c8["ball_x"]["ci95_high"] < 0.0 and c8["ball_y"]["ci95_high"] < 0.0 and c8["our_paddle_y"]["ci95_high"] < TAU_POS):
                cond_ii = False
        if cond_i or cond_ii:
            verdict = "Mixed"
        elif all(lo > 0.0 for lo in c_linear_mean_los.values()):
            verdict = "Falsified"
        else:
            verdict = "Null"
    return {
        "verdict": verdict,
        "h2a_per_primary_probe_labels": dict(per_probe_c4_labels),
        "rule_version": "P1_EXPERIMENT_PROTOCOL.md P1.2 Pre-declaration Addendum item 5",
    }


def per_episode_mae_matrix(pred: np.ndarray, truth: np.ndarray, ep_sub: np.ndarray, eids_unique: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    se_vec = np.zeros(len(eids_unique), dtype=np.float64)
    cnt_vec = np.zeros(len(eids_unique), dtype=np.float64)
    for i_e, ep in enumerate(eids_unique):
        mm = ep_sub == ep
        se_vec[i_e] = np.abs(pred[mm] - truth[mm]).sum()
        cnt_vec[i_e] = max(int(mm.sum()), 1)
    return se_vec, cnt_vec


def bootstrap_diff_self(e1: np.ndarray, c1: np.ndarray, e2: np.ndarray, c2: np.ndarray, n_resamples: int, seed: int) -> dict:
    """Paired episode-cluster bootstrap for MAE1 - MAE2 (pooled frame-weighted MAE per episode resample)."""
    n_ep = e1.shape[0]
    rng = np.random.Generator(np.random.PCG64(seed))
    idx = rng.integers(0, n_ep, size=(n_resamples, n_ep))
    m1 = e1[idx].sum(axis=1) / np.maximum(c1[idx].sum(axis=1), 1)
    m2 = e2[idx].sum(axis=1) / np.maximum(c2[idx].sum(axis=1), 1)
    diff = m1 - m2
    lo, hi = np.percentile(diff, [2.5, 97.5])
    return {"mean_diff": float(np.mean(diff)), "ci95_low": float(lo), "ci95_high": float(hi)}


def self_ci(e: np.ndarray, c: np.ndarray, n_resamples: int, seed: int) -> list[float]:
    rng = np.random.Generator(np.random.PCG64(seed))
    n_ep = e.shape[0]
    idx = rng.integers(0, n_ep, size=(n_resamples, n_ep))
    vals = e[idx].sum(axis=1) / np.maximum(c[idx].sum(axis=1), 1)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def mean_primary_ci(ep_mae_by_target: dict[str, np.ndarray], n_resamples: int, seed: int) -> list[float]:
    """Macro-episode mean of per-episode MAEs averaged equally over the 3 primary position targets."""
    arr = np.mean([ep_mae_by_target[t] for t in PRIMARY_POSITION_TARGETS], axis=0)  # shape (n_ep,)
    rng = np.random.Generator(np.random.PCG64(seed))
    idx = rng.integers(0, arr.shape[0], size=(n_resamples, arr.shape[0]))
    vals = arr[idx].mean(axis=1)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def paired_mean_primary_ci(ep1: dict[str, np.ndarray], ep2: dict[str, np.ndarray], n_resamples: int, seed: int) -> dict:
    d1 = np.mean([ep1[t] for t in PRIMARY_POSITION_TARGETS], axis=0)
    d2 = np.mean([ep2[t] for t in PRIMARY_POSITION_TARGETS], axis=0)
    diff_ep = d1 - d2
    rng = np.random.Generator(np.random.PCG64(seed))
    n_ep = diff_ep.shape[0]
    idx = rng.integers(0, n_ep, size=(n_resamples, n_ep))
    vals = diff_ep[idx].mean(axis=1)
    return {"mean_diff": float(vals.mean()), "ci95_low": float(np.percentile(vals, 2.5)), "ci95_high": float(np.percentile(vals, 97.5))}


def fit_ridge_probes_for_method(
    m: str,
    x_tr: np.ndarray,
    x_va: np.ndarray,
    train_rows: dict,
    val_rows: dict,
    y_tr: dict,
    y_va: dict,
    train_target_mean: dict,
    device: str,
) -> tuple[dict, dict]:
    """Fit ClosedFormRidgeProbe on Train, select lambda_rel by Validation MAE/accuracy. Never touches Test."""
    probe_blobs: dict = {pk: {} for pk in PRIMARY_PROBES + ("rff_128",)}
    val_metrics: dict = {pk: {} for pk in probe_blobs}
    for pk in probe_blobs:
        kind = "linear" if pk == "linear" else "rff"
        h_units = 512 if pk == "rff_512" else 128
        for tgt in ALL_REG_OR_CLS_TARGETS:
            m_tr = target_mask(train_rows, tgt)
            m_va = target_mask(val_rows, tgt)
            candidates = []
            best_lambda, best_score, best_probe = None, None, None
            for lam in LAMBDA_GRID:
                p = ClosedFormRidgeProbe(kind=kind, hidden_units=h_units, seed=RFF_SEED, lambda_rel=lam, device=device)
                p.fit(x_tr[m_tr], y_tr[tgt][m_tr])
                pred_va = p.predict(x_va[m_va]).squeeze(-1).cpu().numpy()
                if tgt in REG_TARGETS:
                    score = float(np.abs(pred_va - y_va[tgt][m_va]).mean())
                else:
                    score = -float(((pred_va > 0) == (y_va[tgt][m_va] > 0)).mean())
                candidates.append({"lambda_rel": float(lam), "val_mae" if tgt in REG_TARGETS else "val_neg_accuracy": float(-score if tgt in REG_TARGETS else score)})
                if best_score is None or score < best_score - 1e-12:
                    best_score = score
                    best_lambda = lam
                    best_probe = p
            probe_blobs[pk][tgt] = best_probe.state_dict()
            pred_best = best_probe.predict(x_va[m_va]).squeeze(-1).cpu().numpy()
            if tgt in REG_TARGETS:
                mae = float(np.abs(pred_best - y_va[tgt][m_va]).mean())
                baseline_mae = float(np.abs(train_target_mean[tgt] - y_va[tgt][m_va]).mean())
                val_metrics[pk][tgt] = {
                    "mae": mae,
                    "train_mean_baseline_mae": baseline_mae,
                    "selected_lambda_rel": best_lambda,
                    "head_param_count": int(best_probe.head_param_count),
                    "lambda_grid_validation": candidates,
                    "n_val_eval": int(m_va.sum()),
                }
            else:
                acc, mf1 = macro_f1_from_pm1(y_va[tgt][m_va], pred_best)
                val_metrics[pk][tgt] = {
                    "accuracy": acc,
                    "macro_f1": mf1,
                    "selected_lambda_rel": best_lambda,
                    "head_param_count": int(best_probe.head_param_count),
                    "lambda_grid_validation": candidates,
                    "n_val_eval": int(m_va.sum()),
                }
    return probe_blobs, val_metrics


def fit_knn_for_method(
    m: str,
    x_tr: np.ndarray,
    x_va: np.ndarray,
    train_rows: dict,
    val_rows: dict,
    y_tr: dict,
    y_va: dict,
    device: str,
) -> tuple[dict, dict]:
    """Select k on Validation by minimizing mean MAE over the 3 primary position targets."""
    # Fit separate kNN index per target's valid mask (ball targets use ball_present train frames, paddle uses all).
    selected_ks: dict[str, int] = {}
    val_metrics: dict[str, dict] = {}
    k_summaries: dict[str, dict[int, float]] = {}

    # Primary targets share a unified k selection rule (mean of 3 target validation MAEs at each k)
    # For ball targets, evaluate each candidate k on its valid val subset; average the 3 MAEs per k.
    mean_mae_per_k: dict[int, float] = {k: 0.0 for k in KNN_K_GRID}
    per_target_preds_at_ks: dict[str, dict[int, np.ndarray]] = {t: {} for t in PRIMARY_POSITION_TARGETS}
    for tgt in PRIMARY_POSITION_TARGETS:
        m_tr = target_mask(train_rows, tgt)
        m_va = target_mask(val_rows, tgt)
        knn = CosineKNNProbe(k=50, device=device).fit(x_tr[m_tr], y_tr[tgt][m_tr])
        preds_k = knn.predict_multi_k(x_va[m_va], k_list=KNN_K_GRID)
        for k in KNN_K_GRID:
            mae_k = float(np.abs(preds_k[k].squeeze(-1).cpu().numpy() - y_va[tgt][m_va]).mean())
            mean_mae_per_k[k] += mae_k / float(len(PRIMARY_POSITION_TARGETS))
            per_target_preds_at_ks[tgt][k] = preds_k[k].squeeze(-1).cpu().numpy()
        del knn
    best_k = min(KNN_K_GRID, key=lambda k: (mean_mae_per_k[k], k))
    selected_ks["__shared_k__"] = best_k

    for tgt in ALL_REG_OR_CLS_TARGETS:
        m_tr = target_mask(train_rows, tgt)
        m_va = target_mask(val_rows, tgt)
        knn = CosineKNNProbe(k=best_k, device=device).fit(x_tr[m_tr], y_tr[tgt][m_tr])
        pred_va = knn.predict(x_va[m_va]).squeeze(-1).cpu().numpy()
        if tgt in REG_TARGETS:
            val_metrics[tgt] = {
                "mae": float(np.abs(pred_va - y_va[tgt][m_va]).mean()),
                "selected_k": best_k,
                "n_train_vectors": int(m_tr.sum()),
                "n_val_eval": int(m_va.sum()),
            }
        else:
            acc, mf1 = macro_f1_from_pm1(y_va[tgt][m_va], pred_va)
            val_metrics[tgt] = {"accuracy": acc, "macro_f1": mf1, "selected_k": best_k, "n_train_vectors": int(m_tr.sum()), "n_val_eval": int(m_va.sum())}
        # Save compact per-target training subset for evaluate-test reload (each target's own subset is small or full)
        val_metrics[tgt]["_knn_state"] = knn.state_dict()
    knn_summary = {
        "selection_rule": "min mean Validation MAE across ball_x, ball_y, our_paddle_y (ties -> smaller k); same k applied to all targets for a method",
        "selected_k": best_k,
        "mean_val_mae_by_k": {str(k): float(v) for k, v in mean_mae_per_k.items()},
        "targets": {t: {k: v for k, v in vm.items() if not k.startswith("_")} for t, vm in val_metrics.items()},
    }
    states = {t: val_metrics[t]["_knn_state"] for t in ALL_REG_OR_CLS_TARGETS}
    return states, knn_summary


# ---------------------------------------------------------------------------
# Stage 1: fit-select (Train & Validation ONLY)
# ---------------------------------------------------------------------------

def stage_fit_select(device: str, dataset_dir: Path, work_dir: Path, frozen_json: Path, check_remote_push_at_test: bool = True) -> None:
    manifest = load_json(dataset_dir / "manifest.json")
    splits = load_json(dataset_dir / "splits.json")
    val_rep = load_json(dataset_dir / "validation_report.json")
    if not val_rep.get("passed", False):
        raise RuntimeError("Dataset validation_report.json did not pass. Refusing to run.")
    assert sha256_file(dataset_dir / "data.npz") == manifest["data_npz_sha256"]
    assert sha256_file(dataset_dir / "labels.npz") == manifest["labels_npz_sha256"]
    if not git_tree_clean(REPO_ROOT):
        raise RuntimeError("Working tree must be clean at fit-select. Commit code, tests, and protocol pre-declaration first.")

    t0 = time.perf_counter()
    print("[fit-select] Loading Train and Validation rows only (Test untouched)...", flush=True)
    train_rows = load_split_rows(dataset_dir, splits["train"])
    val_rows = load_split_rows(dataset_dir, splits["validation"])

    n_warm = 2000
    w_obs, w_nobs = train_rows["obs"][:n_warm], train_rows["next_obs"][:n_warm]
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
    if dataset_dir.resolve() == DEFAULT_DATASET_DIR.resolve() and P1_1_TEST_RESULTS.is_file():
        p1_1_frozen = load_json(REPO_ROOT / "docs" / "research" / "P1_1_FROZEN_CONFIG.json")
        expected_sha = p1_1_frozen["lens"]["lens_sha256"]
        if lens_sha != expected_sha:
            raise RuntimeError(f"P1.2 lens hash {lens_sha} != P1.1 lens hash {expected_sha}; filter bank must be bit-identical!")
    print(f"[fit-select] Lens frozen; lens_sha256={lens_sha} (matches P1.1)", flush=True)

    work_dir.mkdir(parents=True, exist_ok=True)
    lens_path = work_dir / "p1_2_frozen_lens.pt"
    torch.save(lens_enc.state_dict(), lens_path)

    # Fit C normalizations on Train only (streaming over Train episodes)
    c_episodes = []
    tr_eids = np.unique(train_rows["episode_id"])
    for ep in tr_eids:
        c_episodes.append(train_rows["obs"][train_rows["episode_id"] == ep])
    encs = build_encoders(device, lens_enc.state_dict())
    for m in C_METHODS:
        encs[m].fit_normalization_on_episodes(c_episodes)
    del c_episodes
    torch.cuda.empty_cache()

    # Save C normalization state so evaluate-test uses exact frozen mu/sigma (no refit)
    c_norm_path = work_dir / "p1_2_c_norm_stats.pt"
    torch.save({m: {"mu_c": encs[m].mu_c.cpu(), "sigma_c": encs[m].sigma_c.cpu()} for m in C_METHODS}, c_norm_path)

    y_tr = make_targets(train_rows)
    y_va = make_targets(val_rows)
    train_target_std = {t: float(y_tr[t][target_mask(train_rows, t)].std()) for t in REG_TARGETS}
    train_target_mean = {t: float(y_tr[t][target_mask(train_rows, t)].mean()) for t in REG_TARGETS}

    all_ridge_blobs: dict = {}
    all_knn_blobs: dict = {}
    val_metrics: dict = {}
    knn_val_summaries: dict = {}
    latency_stats: dict = {}
    peak_gpu_mb = 0.0

    use_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    for m in METHODS:
        if use_cuda:
            torch.cuda.reset_peak_memory_stats(device)
        x_tr = encode_split_by_episode(train_rows, encs[m])
        x_va = encode_split_by_episode(val_rows, encs[m])
        if use_cuda:
            peak_gpu_mb = max(peak_gpu_mb, torch.cuda.max_memory_allocated(device) / (1024 ** 2))

        # Online sequential process() latency on Train frames (up to 5,000)
        lat_n = int(min(5000, len(train_rows["obs"])))
        sample_idx = np.linspace(0, len(train_rows["obs"]) - 1, lat_n, dtype=np.int64)
        for j in range(min(200, len(train_rows["obs"]))):
            encs[m].process(train_rows["obs"][j])
        times = []
        for idx in sample_idx:
            t_a = time.perf_counter()
            _ = encs[m].process(train_rows["obs"][int(idx)])
            times.append((time.perf_counter() - t_a) * 1000.0)
        ta = np.sort(np.asarray(times))
        latency_stats[m] = {
            "state_dim": int(encs[m].state_dim),
            "bytes_per_state_float32": int(encs[m].state_dim * 4),
            "process_median_ms": float(np.median(ta)),
            "process_p95_ms": float(np.percentile(ta, 95)),
            "process_mean_ms": float(ta.mean()),
            "process_throughput_states_per_sec": float(1000.0 / ta.mean()),
        }

        r_blobs, r_val = fit_ridge_probes_for_method(m, x_tr, x_va, train_rows, val_rows, y_tr, y_va, train_target_mean, device)
        k_blobs, k_val = fit_knn_for_method(m, x_tr, x_va, train_rows, val_rows, y_tr, y_va, device)
        all_ridge_blobs[m] = r_blobs
        # Store kNN blobs separately on CPU to keep memory low
        all_knn_blobs[m] = k_blobs
        val_metrics[m] = {**r_val, "knn_cos": k_val["targets"]}
        knn_val_summaries[m] = {k: v for k, v in k_val.items() if k != "targets"}

        # Serialize C normalization state for this encoder into a dict (evaluate-test reconstructs from it)
        val_metrics[m]["_meta"] = {}
        print(
            f"[fit-select] {m:16s} dim={encs[m].state_dim:4d} | val linear MAE: "
            + ", ".join(f"{t}={val_metrics[m]['linear'][t]['mae']:.3f}" for t in PRIMARY_POSITION_TARGETS)
            + f" | knn k={k_val['selected_k']}, val kNN MAE: "
            + ", ".join(f"{t}={val_metrics[m]['knn_cos'][t]['mae']:.3f}" for t in PRIMARY_POSITION_TARGETS),
            flush=True,
        )
        del x_tr, x_va
        torch.cuda.empty_cache()

    ridge_path = work_dir / "p1_2_frozen_probes.pt"
    torch.save(all_ridge_blobs, ridge_path)
    knn_path = work_dir / "p1_2_frozen_knn.pt"
    torch.save(all_knn_blobs, knn_path)

    # Primary candidate selection on Validation ONLY (for P1.3 base selection later, and headline summary)
    # Rule: best C variant by lowest average validation MAE over the 3 primary position targets averaged across linear and rff_512.
    c_val_scores = {}
    for m in C_METHODS:
        c_val_scores[m] = float(np.mean([
            np.mean([val_metrics[m][pk][t]["mae"] for t in PRIMARY_POSITION_TARGETS])
            for pk in PRIMARY_PROBES
        ]))
    best_c_by_val = min(C_METHODS, key=lambda m: (c_val_scores[m], C_METHODS.index(m)))
    print(f"[fit-select] Validation-only best C variant (mean of primary MAEs across linear & rff_512): {best_c_by_val} ({c_val_scores[best_c_by_val]:.3f} px)", flush=True)

    # Drop internal non-json fields from val_metrics
    clean_val_metrics = json.loads(json.dumps(val_metrics, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else o))
    for m in clean_val_metrics:
        clean_val_metrics[m].pop("_meta", None)

    frozen_cfg = {
        "experiment": "P1.2 — Spatial Organization and Pooling (H2)",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit_at_fit_select": git_out(["rev-parse", "HEAD"], REPO_ROOT),
        "check_remote_push_at_test": bool(check_remote_push_at_test),
        "dataset": {
            "data_npz_sha256": manifest["data_npz_sha256"],
            "labels_npz_sha256": manifest["labels_npz_sha256"],
            "splits_json_sha256": manifest["splits_json_sha256"],
            "train_episode_counts": {sp: int(len(splits[sp])) for sp in ("train", "validation", "test")},
        },
        "lens": {
            "lens_sha256": lens_sha,
            "fit_split": "train only (first 2,000 transitions in ascending episode_id order)",
            "lens_warmup_steps": n_warm,
            "lens_state_file": str(lens_path.relative_to(REPO_ROOT)) if lens_path.is_relative_to(REPO_ROOT) else str(lens_path),
            "lens_state_file_sha256": sha256_file(lens_path),
        },
        "c_normalization": {
            "rule": "mu, sigma (population std) per element computed on ALL Train observations; z = clamp((x-mu)/(sigma+1e-4), -5, +5)",
            "fit_split": "train only",
            "c_norm_state_file": str(c_norm_path.relative_to(REPO_ROOT)) if c_norm_path.is_relative_to(REPO_ROOT) else str(c_norm_path),
            "c_norm_state_file_sha256": sha256_file(c_norm_path),
        },
        "probes": {
            "ridge_weights_file": str(ridge_path.relative_to(REPO_ROOT)) if ridge_path.is_relative_to(REPO_ROOT) else str(ridge_path),
            "ridge_weights_file_sha256": sha256_file(ridge_path),
            "knn_weights_file": str(knn_path.relative_to(REPO_ROOT)) if knn_path.is_relative_to(REPO_ROOT) else str(knn_path),
            "knn_weights_file_sha256": sha256_file(knn_path),
            "kinds": list(ALL_PROBE_KINDS),
            "primary_probes": list(PRIMARY_PROBES),
            "secondary_probe": "knn_cos (non-backprop cosine k-NN; never overrides H2 verdict)",
            "lambda_rel_grid": list(LAMBDA_GRID),
            "knn_k_grid": list(KNN_K_GRID),
            "rff_seed": RFF_SEED,
            "rff_hidden_units": {"rff_512": 512, "rff_128": 128},
            "fit_rows": "train split only; lambda_rel and k selected on validation only (no refit on train+val)",
            "train_target_std": train_target_std,
            "train_target_mean": train_target_mean,
        },
        "methods": {m: int(encs[m].state_dim) for m in METHODS},
        "acceptance": {
            "tau_pos_px": TAU_POS,
            "protocol_section": "P1_EXPERIMENT_PROTOCOL.md -> P1.2 Pre-declaration Addendum",
            "overall_h2_rule": "Supported iff C_4x4_disjoint H2a Supported on both linear and rff_512; Mixed per addendum conditions (i)/(ii); Falsified if all C have lo_mean>0 on linear; Null otherwise.",
            "secondary_questions": "C_8x8 vs A_32 at matched 1024-d; knn_cos behavior (descriptive, no pass/fail forced).",
        },
        "validation_only_selection": {
            "best_c_variant_by_val_mean_primary_mae": best_c_by_val,
            "c_val_mean_primary_mae": c_val_scores,
            "note": "Computed ONLY on Validation split. Used for transparent reporting and later H3 base-representation ranking.",
        },
        "bootstrap": {"resamples": BOOTSTRAP_RESAMPLES, "seed": BOOTSTRAP_SEED, "unit": "whole held-out test episode (cluster bootstrap, paired)"},
        "latency_and_cost_train_only": latency_stats,
        "peak_gpu_memory_mb_during_fit_encode": float(peak_gpu_mb),
        "validation_metrics": clean_val_metrics,
        "knn_validation_summaries": knn_val_summaries,
        "elapsed_fit_select_seconds": float(time.perf_counter() - t0),
    }
    frozen_json.parent.mkdir(parents=True, exist_ok=True)
    frozen_json.write_text(json.dumps(frozen_cfg, indent=2), encoding="utf-8")
    print(f"[fit-select] Done in {frozen_cfg['elapsed_fit_select_seconds']:.1f}s. Wrote {frozen_json}", flush=True)
    print(f"[fit-select] Commit AND push to origin main before running --stage evaluate-test.", flush=True)


# ---------------------------------------------------------------------------
# Stage 2: evaluate-test (held-out Test evaluated once on pushed frozen config)
# ---------------------------------------------------------------------------

def verify_freeze_gates(frozen_json: Path, repo_root: Path = REPO_ROOT, check_remote: bool = True) -> dict:
    if not frozen_json.is_file():
        raise RuntimeError(f"Frozen config missing: {frozen_json}")
    if not git_tree_clean(repo_root):
        raise RuntimeError("Working tree dirty. Commit and push frozen config before evaluate-test.")
    rel = str(frozen_json.relative_to(repo_root))
    untracked = subprocess.run(["git", "ls-files", "--error-unmatch", rel], cwd=repo_root, capture_output=True, text=True)
    if untracked.returncode != 0:
        raise RuntimeError(f"Frozen config {rel} is not tracked by git. Commit it first.")
    diff = git_out(["diff", "HEAD", "--", rel], repo_root)
    if diff.strip() != "":
        raise RuntimeError(f"Frozen config {rel} differs from committed HEAD.")
    head = git_out(["rev-parse", "HEAD"], repo_root)
    remote_sha = None
    if check_remote:
        ls_remote = git_out(["ls-remote", "origin", "refs/heads/main"], repo_root, check=True)
        if not ls_remote.strip():
            raise RuntimeError("origin/main not found on remote. Push frozen config to origin main first.")
        remote_sha = ls_remote.split()[0]
        if remote_sha != head:
            raise RuntimeError(f"Local HEAD ({head[:10]}) != origin/main ({remote_sha[:10]}). Push freeze to GitHub before touching Test!")
    return {"head_commit": head, "origin_main_commit": remote_sha, "frozen_config_sha256": sha256_file(frozen_json)}


def stage_evaluate_test(
    device: str,
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    work_dir: Path = DEFAULT_WORK_DIR,
    frozen_json: Path = DEFAULT_FROZEN_JSON,
    out_json: Path = DEFAULT_OUT_JSON,
    check_remote: bool | None = None,
) -> None:
    frozen = load_json(frozen_json)
    if check_remote is None:
        check_remote = bool(frozen.get("check_remote_push_at_test", True))
    gates = verify_freeze_gates(frozen_json, REPO_ROOT, check_remote=check_remote)

    def rel_path(p_str: str) -> Path:
        p = Path(p_str)
        return p if p.is_absolute() else REPO_ROOT / p

    if sha256_file(rel_path(frozen["lens"]["lens_state_file"])) != frozen["lens"]["lens_state_file_sha256"]:
        raise RuntimeError("Frozen lens file checksum mismatch")
    if sha256_file(rel_path(frozen["c_normalization"]["c_norm_state_file"])) != frozen["c_normalization"]["c_norm_state_file_sha256"]:
        raise RuntimeError("Frozen C normalization file checksum mismatch")
    if sha256_file(rel_path(frozen["probes"]["ridge_weights_file"])) != frozen["probes"]["ridge_weights_file_sha256"]:
        raise RuntimeError("Frozen ridge probe weights checksum mismatch")
    if sha256_file(rel_path(frozen["probes"]["knn_weights_file"])) != frozen["probes"]["knn_weights_file_sha256"]:
        raise RuntimeError("Frozen kNN weights checksum mismatch")

    manifest = load_json(dataset_dir / "manifest.json")
    assert sha256_file(dataset_dir / "data.npz") == frozen["dataset"]["data_npz_sha256"], "data.npz differs from frozen config hash"
    assert sha256_file(dataset_dir / "data.npz") == manifest["data_npz_sha256"]
    assert sha256_file(dataset_dir / "labels.npz") == manifest["labels_npz_sha256"]

    print(f"[evaluate-test] Frozen gates passed (HEAD={gates['head_commit']}, origin/main={gates['origin_main_commit']}). Loading Test split...", flush=True)
    t0 = time.perf_counter()
    splits = load_json(dataset_dir / "splits.json")
    test_rows = load_split_rows(dataset_dir, splits["test"])
    y_te = make_targets(test_rows)
    eids_unique = np.unique(test_rows["episode_id"])
    n_test_episodes = len(eids_unique)
    if n_test_episodes != int(frozen["dataset"]["train_episode_counts"]["test"]):
        raise RuntimeError(f"Test episode count {n_test_episodes} != frozen expected {frozen['dataset']['train_episode_counts']['test']}")

    lens_sd = torch.load(rel_path(frozen["lens"]["lens_state_file"]), map_location=device, weights_only=False)
    c_norm_sd = torch.load(rel_path(frozen["c_normalization"]["c_norm_state_file"]), map_location="cpu", weights_only=False)
    encs = build_encoders(device, lens_sd)
    if encs["B_f"].lens_sha256() != frozen["lens"]["lens_sha256"]:
        raise RuntimeError("Loaded lens SHA mismatch vs frozen config")
    for m in C_METHODS:
        encs[m].mu_c = c_norm_sd[m]["mu_c"].to(device=device, dtype=torch.float32).clone()
        encs[m].sigma_c = c_norm_sd[m]["sigma_c"].to(device=device, dtype=torch.float32).clone()
        encs[m].normalization_fit_split = "train"

    ridge_blobs = torch.load(rel_path(frozen["probes"]["ridge_weights_file"]), map_location="cpu", weights_only=False)
    knn_blobs = torch.load(rel_path(frozen["probes"]["knn_weights_file"]), map_location="cpu", weights_only=False)

    m_tr_std = frozen["probes"]["train_target_std"]
    results: dict = {"methods": {}}
    scatter_data: dict[str, np.ndarray] = {}
    ep_csv_rows: list[dict] = []

    for m in METHODS:
        feats = encode_split_by_episode(test_rows, encs[m])
        results["methods"][m] = {}
        for pk in ALL_PROBE_KINDS:
            results["methods"][m][pk] = {"targets": {}}
            targets_out = results["methods"][m][pk]["targets"]
            for tgt in ALL_REG_OR_CLS_TARGETS:
                m_te = target_mask(test_rows, tgt)
                if pk == "knn_cos":
                    sd = knn_blobs[m][tgt]
                    knn = CosineKNNProbe(k=int(sd["k"]), device=device)
                    # Load tensor index in chunks onto GPU to bound memory: here sd size ~ few hundred MB -> fits directly
                    knn.load_state_dict(sd)
                    pred = knn.predict(feats[m_te], k=int(sd["k"])).squeeze(-1).cpu().numpy()
                    del knn
                    extra = {"selected_k": int(sd["k"])}
                else:
                    p = ClosedFormRidgeProbe(device=device)
                    p.load_state_dict(ridge_blobs[m][pk][tgt])
                    pred = p.predict(feats[m_te]).squeeze(-1).cpu().numpy()
                    extra = {
                        "selected_lambda_rel": frozen["validation_metrics"][m][pk][tgt]["selected_lambda_rel"],
                        "head_param_count": int(p.head_param_count),
                    }
                    del p
                torch.cuda.empty_cache()

                truth = y_te[tgt][m_te]
                ep_sub = test_rows["episode_id"][m_te]
                if tgt in REG_TARGETS:
                    mae = float(np.abs(pred - truth).mean())
                    rmse = float(np.sqrt(np.mean((pred - truth) ** 2)))
                    r2 = float(1.0 - np.sum((pred - truth) ** 2) / np.sum((truth - truth.mean()) ** 2))
                    se_vec, cnt_vec = per_episode_mae_matrix(pred, truth, ep_sub, eids_unique)
                    ci = self_ci(se_vec, cnt_vec, BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED)
                    tgt_stats = {
                        "mae": mae,
                        "mae_ci95": ci,
                        "rmse": rmse,
                        "nrmse_train_std": rmse / float(m_tr_std[tgt]),
                        "r2": r2,
                        "n_test_eval": int(m_te.sum()),
                        "per_ep_mae_mean": float((se_vec / np.maximum(cnt_vec, 1.0)).mean()),
                        "head_param_count": extra.get("head_param_count"),
                        **extra,
                        "_se_vec": se_vec, "_cnt_vec": cnt_vec,
                        "_ep_mae": se_vec / np.maximum(cnt_vec, 1.0),
                    }
                    if tgt == "separation_y":
                        tgt_stats["relative_sep_error"] = float(np.abs(pred - truth).mean() / truth.mean())
                    if m in ("A_16", "B_f", "C_4x4_disjoint", "C_8x8") and tgt in ("ball_x", "our_paddle_y") and pk in ("linear", "rff_512"):
                        scatter_data[f"{m}__{pk}__{tgt}__pred"] = pred.astype(np.float32)
                        scatter_data[f"{m}__{pk}__{tgt}__true"] = truth.astype(np.float32)
                else:
                    acc, mf1 = macro_f1_from_pm1(truth, pred)
                    correct = ((pred > 0) == (truth > 0)).astype(np.float64)
                    se_vec, cnt_vec = per_episode_mae_matrix(correct, np.ones_like(correct), ep_sub, eids_unique)
                    ci = self_ci(se_vec, cnt_vec, BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED)
                    tgt_stats = {
                        "accuracy": acc, "accuracy_ci95": ci, "macro_f1": mf1,
                        "n_test_eval": int(m_te.sum()), **extra,
                        "_se_vec": se_vec, "_cnt_vec": cnt_vec,
                    }
                targets_out[tgt] = tgt_stats

            ep_mae_by_t = {t: targets_out[t]["_ep_mae"] for t in PRIMARY_POSITION_TARGETS}
            mean3_ci = mean_primary_ci(ep_mae_by_t, BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED)
            results["methods"][m][pk]["mean_primary_3pos_mae_ep_mean"] = float(np.mean(list(ep_mae_by_t.values()), axis=0).mean())
            results["methods"][m][pk]["mean_primary_3pos_mae_ci95"] = mean3_ci
            results["methods"][m][pk]["mean_position_mae_equal_target_avg_4pos"] = float(np.mean([targets_out[t]["mae"] for t in ("ball_x", "ball_y", "our_paddle_y", "cpu_paddle_y")]))

        # Per-episode CSV rows
        for pk in ALL_PROBE_KINDS:
            for tgt in ALL_REG_OR_CLS_TARGETS:
                ts = targets_out[tgt]
                base_row = {"method": m, "probe": pk, "target": tgt}
                if tgt in REG_TARGETS:
                    base_row.update({"mae": ts["mae"], "mae_ci95_low": ts["mae_ci95"][0], "mae_ci95_high": ts["mae_ci95"][1], "rmse": ts["rmse"], "r2": ts["r2"], "n_test_eval": ts["n_test_eval"]})
                else:
                    base_row.update({"accuracy": ts["accuracy"], "macro_f1": ts["macro_f1"], "n_test_eval": ts["n_test_eval"]})
                ep_csv_rows.append(base_row)
        del feats

    # Paired comparisons (same episode bootstrap resamples across all pairs)
    pairs = [("C_4x4_disjoint", "B_f"), ("C_2x2", "B_f"), ("C_8x8", "B_f"), ("C_8x8", "A_32"), ("C_8x8", "A_16"), ("C_4x4_disjoint", "A_16")]
    paired_results: dict = {}
    for pk in ALL_PROBE_KINDS:
        paired_results[pk] = {}
        for m1, m2 in pairs:
            key = f"{m1}_minus_{m2}"
            paired_results[pk][key] = {}
            for tgt in REG_TARGETS:
                t1 = results["methods"][m1][pk]["targets"][tgt]
                t2 = results["methods"][m2][pk]["targets"][tgt]
                paired_results[pk][key][tgt] = bootstrap_diff_self(t1["_se_vec"], t1["_cnt_vec"], t2["_se_vec"], t2["_cnt_vec"], BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED + 101)
            ep1 = {t: results["methods"][m1][pk]["targets"][t]["_ep_mae"] for t in PRIMARY_POSITION_TARGETS}
            ep2 = {t: results["methods"][m2][pk]["targets"][t]["_ep_mae"] for t in PRIMARY_POSITION_TARGETS}
            paired_results[pk][key]["__mean_primary__"] = paired_mean_primary_ci(ep1, ep2, BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED + 202)

    # H2 verdict per exact pre-declared rule
    per_probe_c4_labels = {pk: label_c4_vs_bf_for_probe(paired_results[pk]["C_4x4_disjoint_minus_B_f"]) for pk in PRIMARY_PROBES}
    c8_vs_bf_per_probe = {pk: paired_results[pk]["C_8x8_minus_B_f"] for pk in PRIMARY_PROBES}
    c_linear_mean_los = {m: paired_results["linear"][f"{m}_minus_B_f"]["__mean_primary__"]["ci95_low"] for m in C_METHODS}
    results["h2_verdict"] = compute_h2_verdict(per_probe_c4_labels, c8_vs_bf_per_probe, c_linear_mean_los)
    results["h2_verdict"]["c4_labels_by_probe"] = per_probe_c4_labels
    results["h2_verdict"]["best_c_variant_on_validation"] = frozen["validation_only_selection"]["best_c_variant_by_val_mean_primary_mae"]
    results["paired_comparisons"] = paired_results

    # Baseline drift identity check vs P1.1 saved test results
    identity_check = {"status": "skipped", "reason": "p1_1_test_results.json not present (synthetic fixture)"}
    if dataset_dir.resolve() == DEFAULT_DATASET_DIR.resolve() and P1_1_TEST_RESULTS.is_file():
        p11 = load_json(P1_1_TEST_RESULTS)
        max_drift = 0.0
        per_check = {}
        for m in ("A_16", "A_32", "B_f"):
            for pk in PRIMARY_PROBES:
                for tgt in REG_TARGETS:
                    cur = results["methods"][m][pk]["targets"][tgt]["mae"]
                    ref = p11["methods"][m][pk]["targets"][tgt]["mae"]
                    drift = abs(cur - ref)
                    max_drift = max(max_drift, drift)
                    per_check[f"{m}/{pk}/{tgt}"] = drift
        if max_drift >= 1e-5:
            raise RuntimeError(f"Baseline test metrics drifted from P1.1 by {max_drift:.6g} (>= 1e-5). Pipeline is not bit-reproducible!")
        identity_check = {"status": "passed", "max_abs_mae_drift_vs_p1_1": float(max_drift), "checked_cells": len(per_check)}
    results["p1_1_baseline_identity_check"] = identity_check
    results["frozen_gates"] = gates
    results["frozen_config_sha256"] = gates["frozen_config_sha256"]
    results["dataset_episode_counts"] = frozen["dataset"]["train_episode_counts"]
    results["methods_dim"] = frozen["methods"]
    results["latency_and_cost_train_only"] = frozen["latency_and_cost_train_only"]
    results["elapsed_test_eval_seconds"] = float(time.perf_counter() - t0)

    clean_methods = json.loads(json.dumps(results["methods"], default=lambda o: o.tolist() if isinstance(o, np.ndarray) else o))
    for m in clean_methods:
        for pk in clean_methods[m]:
            for tgt in clean_methods[m][pk]["targets"]:
                clean_methods[m][pk]["targets"][tgt] = {k: v for k, v in clean_methods[m][pk]["targets"][tgt].items() if not k.startswith("_")}
    results["methods"] = clean_methods

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    work_dir_out = work_dir / "p1_2_test_results.json"
    work_dir_out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    np.savez_compressed(work_dir / "p1_2_scatter_samples.npz", **scatter_data)

    csv_path = work_dir / "p1_2_test_metrics.csv"
    all_cols = sorted({k for r in ep_csv_rows for k in r.keys()})
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=all_cols)
        w.writeheader()
        w.writerows(ep_csv_rows)

    print(f"[evaluate-test] Done in {results['elapsed_test_eval_seconds']:.1f}s.", flush=True)
    print(f"[evaluate-test] H2 verdict: {results['h2_verdict']['verdict']} | per-probe H2a labels: {per_probe_c4_labels}", flush=True)
    print(f"[evaluate-test] P1.1 baseline identity check: {identity_check['status']} ({identity_check.get('max_abs_mae_drift_vs_p1_1', 'n/a')})", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("fit-select", "evaluate-test"), required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.stage == "fit-select":
        stage_fit_select(args.device, DEFAULT_DATASET_DIR, DEFAULT_WORK_DIR, DEFAULT_FROZEN_JSON)
    else:
        stage_evaluate_test(args.device)


if __name__ == "__main__":
    main()
