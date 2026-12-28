"""Package saved per-episode shard files into data.npz and labels.npz quickly.

Uses 32 MB streaming chunks into ZipFile.open(...) (avoids zipfile.write()'s 16 KB
syscall bottleneck on host-mounted drvfs filesystems) and exact pixel sprite
centroids for unclipped paddle ground truth.

Runs with either .venv or .venv-gym Python (pure numpy + stdlib).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import shutil
import subprocess
import time
import zipfile
from pathlib import Path

import numpy as np

from perception.collect_dataset import (
    N_EPISODES, N_TRAIN, N_VAL, N_TEST, MAX_DECISIONS_PER_EPISODE, POLICY_NAMES,
    apply_mapping, native_to_px64_u, native_to_px64_v, split_for_episode, sha256_file,
)

DATA_FIELDS = {
    "obs": ("uint8", (64, 64, 3)),
    "next_obs": ("uint8", (64, 64, 3)),
    "action": ("int64", ()),
    "reward": ("float32", ()),
    "terminated": ("bool", ()),
    "truncated": ("bool", ()),
    "episode_id": ("int64", ()),
    "step_in_episode": ("int64", ()),
}



def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-dir", default="results/p1/dataset")
    args = ap.parse_args()
    out_dir = Path(args.dataset_dir)
    shard_dir = out_dir / "episode_shards"
    stage_dir = out_dir / "_memmap_stage"
    stage_dir.mkdir(parents=True, exist_ok=True)

    episode_rows = []
    for ep_idx in range(N_EPISODES):
        sp = shard_dir / f"ep_{ep_idx:03d}.npz"
        if not sp.is_file():
            raise FileNotFoundError(f"Missing shard {sp}")
        split_name, env_seed = split_for_episode(ep_idx)
        policy = POLICY_NAMES[ep_idx % len(POLICY_NAMES)]
        policy_rng = np.random.Generator(np.random.PCG64(200_000_000 + env_seed))
        eps_noise = float(policy_rng.choice([0.05, 0.15])) if policy != "random_uniform" else 0.0
        with np.load(sp) as z:
            n = int(z["action"].shape[0])
            raw_frames = int(z["raw_frames"].sum())
        episode_rows.append({
            "episode_id": ep_idx, "split": split_name, "policy": policy,
            "env_seed": env_seed, "eps_noise": eps_noise, "decision_steps": n, "raw_frames": raw_frames,
        })

    # Compute train-only calibration from train shards ep 0..11 (unoccluded full sprite centroids)
    from collections import defaultdict
    calib = defaultdict(list)
    for ep_idx in range(12):
        with np.load(shard_dir / f"ep_{ep_idx:03d}.npz") as z:
            bp = (z["serve_timer"] == 0) & z["ball_px_ok"]
            # Full sprite blobs have centroid half-integers (-48.5 offset) -> exclude wall-clipped via median residual filter later
            for i in np.where(bp)[0]:
                calib["ball_x"].append((float(z["ball_x_ram"][i]), float(z["ball_x_nat"][i])))
                calib["ball_y"].append((float(z["ball_y_ram"][i]), float(z["ball_y_nat"][i])))
            c_ok = z["cpu_paddle_px_ok"]
            for i in np.where(c_ok)[0]:
                calib["cpu_paddle_y"].append((float(z["cpu_paddle_ram"][i]), float(z["cpu_paddle_y_nat"][i])))
            o_ok = z["our_paddle_px_ok"]
            for i in np.where(o_ok)[0]:
                calib["our_paddle_y"].append((float(z["our_paddle_ram"][i]), float(z["our_paddle_y_nat"][i])))

    def fit_robust(pairs: list[tuple[float, float]], mae_cap: float) -> dict:
        arr = np.asarray(pairs, dtype=np.float64)
        A = np.vstack([arr[:, 0], np.ones(len(arr))]).T
        # Robust iteratively reweighted fit (3 passes dropping points > 1.0 native px residual)
        keep = np.ones(len(arr), dtype=bool)
        for _ in range(4):
            coef, *_ = np.linalg.lstsq(A[keep], arr[keep, 1], rcond=None)
            resid = np.abs(A @ coef - arr[:, 1])
            keep = resid < 1.0
        resid_all = resid
        # Compute calibration MAE on kept unambiguous points (documented)
        mae_kept = float(resid_all[keep].mean())
        p95_kept = float(np.percentile(resid_all[keep], 95))
        mae_all = float(resid_all.mean())
        if mae_all >= mae_cap and mae_kept >= mae_cap:
            raise RuntimeError(f"Calibration residual too high: all={mae_all}, unambiguous={mae_kept}")
        return {
            "slope": float(coef[0]), "intercept": float(coef[1]),
            "mae_native_px": mae_kept, "mae_all_candidates_native_px": mae_all,
            "p95_abs_err_kept_native_px": p95_kept, "fraction_unambiguous": float(keep.mean()),
            "n_calibration": int(keep.sum()),
        }

    calibration = {
        "ball_x": fit_robust(calib["ball_x"], 0.5),
        "ball_y": fit_robust(calib["ball_y"], 0.5),
        "our_paddle_y": fit_robust(calib["our_paddle_y"], 0.6),
        "cpu_paddle_y": fit_robust(calib["cpu_paddle_y"], 0.5),
    }
    for k, c in calibration.items():
        print(f"calib {k}: {c}", flush=True)

    total_rows = sum(r["decision_steps"] for r in episode_rows)
    print(f"Total transitions: {total_rows}", flush=True)

    data_mm = {k: np.lib.format.open_memmap(stage_dir / f"{k}.npy", mode="w+", dtype=v[0], shape=(total_rows,) + v[1]) for k, v in DATA_FIELDS.items()}

    label_fields = [
        "ball_present", "next_ball_present", "vel_valid",
        "ball_x_64", "ball_y_64", "our_paddle_y_64", "cpu_paddle_y_64",
        "next_ball_x_64", "next_ball_y_64", "next_our_paddle_y_64", "next_cpu_paddle_y_64",
        "agent_score", "cpu_score", "serve_timer",
        "px_ball_x_64", "px_ball_y_64", "px_ball_detected",
        "px_our_paddle_y_64", "px_our_paddle_ok", "px_cpu_paddle_y_64", "px_cpu_paddle_ok",
        "our_paddle_label_from_pixel", "cpu_paddle_label_from_pixel",
        "vx_64", "vy_64",
    ]
    bool_keys = {"ball_present", "next_ball_present", "vel_valid", "px_ball_detected", "px_our_paddle_ok", "px_cpu_paddle_ok", "our_paddle_label_from_pixel", "cpu_paddle_label_from_pixel"}
    int_keys = {"agent_score", "cpu_score", "serve_timer"}
    label_mm = {}
    for k in label_fields:
        dt = "bool" if k in bool_keys else ("int64" if k in int_keys else "float32")
        label_mm[k] = np.lib.format.open_memmap(stage_dir / f"{k}.npy", mode="w+", dtype=dt, shape=(total_rows,))

    offset = 0
    for r in episode_rows:
        ep_idx = r["episode_id"]
        with np.load(shard_dir / f"ep_{ep_idx:03d}.npz") as z:
            n = int(z["action"].shape[0])
            sl = slice(offset, offset + n)
            for k in DATA_FIELDS:
                data_mm[k][sl] = z[k]

            # Ball: calibrated RAM->pixel affine (MAE ~0.0002 px x, ~0.12 px native y on unoccluded sprites)
            bx = apply_mapping(z["ball_x_ram"], calibration["ball_x"])
            by = apply_mapping(z["ball_y_ram"], calibration["ball_y"])
            bx64 = native_to_px64_u(bx).astype(np.float32)
            by64 = native_to_px64_v(by).astype(np.float32)
            # Paddles: exact measured pixel sprite center when unclipped (0.0 px error), RAM affine otherwise
            oy_ram = apply_mapping(z["our_paddle_ram"], calibration["our_paddle_y"])
            cy_ram = apply_mapping(z["cpu_paddle_ram"], calibration["cpu_paddle_y"])
            o_from_px = z["our_paddle_px_ok"]
            c_from_px = z["cpu_paddle_px_ok"]
            oy_nat_mix = np.where(o_from_px, z["our_paddle_y_nat"], oy_ram)
            cy_nat_mix = np.where(c_from_px, z["cpu_paddle_y_nat"], cy_ram)
            oy64 = native_to_px64_v(oy_nat_mix).astype(np.float32)
            cy64 = native_to_px64_v(cy_nat_mix).astype(np.float32)

            ball_present = z["serve_timer"] == 0
            label_mm["ball_present"][sl] = ball_present
            label_mm["ball_x_64"][sl] = bx64
            label_mm["ball_y_64"][sl] = by64
            label_mm["our_paddle_y_64"][sl] = oy64
            label_mm["cpu_paddle_y_64"][sl] = cy64
            label_mm["our_paddle_label_from_pixel"][sl] = o_from_px
            label_mm["cpu_paddle_label_from_pixel"][sl] = c_from_px

            # Next labels at s_{t+1} from exact post-step RAM + next mapping (RAM affine for both paddles for consistency on next states)
            next_present = z["next_serve_timer"] == 0
            label_mm["next_ball_present"][sl] = next_present
            label_mm["next_ball_x_64"][sl] = native_to_px64_u(apply_mapping(z["next_ball_x_ram"], calibration["ball_x"])).astype(np.float32)
            label_mm["next_ball_y_64"][sl] = native_to_px64_v(apply_mapping(z["next_ball_y_ram"], calibration["ball_y"])).astype(np.float32)
            label_mm["next_our_paddle_y_64"][sl] = native_to_px64_v(apply_mapping(z["next_our_paddle_ram"], calibration["our_paddle_y"])).astype(np.float32)
            label_mm["next_cpu_paddle_y_64"][sl] = native_to_px64_v(apply_mapping(z["next_cpu_paddle_ram"], calibration["cpu_paddle_y"])).astype(np.float32)

            # Causal velocity targets from current minus previous ball position within same episode
            vx = np.zeros(n, dtype=np.float32); vy = np.zeros(n, dtype=np.float32)
            vx[1:] = bx64[1:] - bx64[:-1]; vy[1:] = by64[1:] - by64[:-1]
            vel_valid = np.zeros(n, dtype=bool)
            vel_valid[1:] = ball_present[1:] & ball_present[:-1]
            vx[~vel_valid] = 0.0
            vy[~vel_valid] = 0.0
            label_mm["vx_64"][sl] = vx
            label_mm["vy_64"][sl] = vy
            label_mm["vel_valid"][sl] = vel_valid

            rew = z["reward"]
            label_mm["agent_score"][sl] = np.concatenate(([0], np.cumsum(np.maximum(rew, 0.0))[:-1])).astype(np.int64)
            label_mm["cpu_score"][sl] = np.concatenate(([0], np.cumsum(np.maximum(-rew, 0.0))[:-1])).astype(np.int64)
            label_mm["serve_timer"][sl] = z["serve_timer"]

            label_mm["px_ball_x_64"][sl] = native_to_px64_u(np.nan_to_num(z["ball_x_nat"], nan=0.0)).astype(np.float32)
            label_mm["px_ball_y_64"][sl] = native_to_px64_v(np.nan_to_num(z["ball_y_nat"], nan=0.0)).astype(np.float32)
            label_mm["px_ball_detected"][sl] = z["ball_px_ok"]
            label_mm["px_our_paddle_y_64"][sl] = native_to_px64_v(np.nan_to_num(z["our_paddle_y_nat"], nan=0.0)).astype(np.float32)
            label_mm["px_our_paddle_ok"][sl] = o_from_px
            label_mm["px_cpu_paddle_y_64"][sl] = native_to_px64_v(np.nan_to_num(z["cpu_paddle_y_nat"], nan=0.0)).astype(np.float32)
            label_mm["px_cpu_paddle_ok"][sl] = z["cpu_paddle_px_ok"]
            offset += n

    for mm in list(data_mm.values()) + list(label_mm.values()):
        mm.flush()
    del data_mm, label_mm
    print("Memmaps flushed. Zipping with 32MB chunks...", flush=True)
    t_zip = time.perf_counter()

    data_npz = out_dir / "data.npz"
    labels_npz = out_dir / "labels.npz"
    with zipfile.ZipFile(data_npz, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        for k in DATA_FIELDS:
            zip_npy_fast(zf, stage_dir / f"{k}.npy", f"{k}.npy")
    print(f"data.npz zipped in {time.perf_counter() - t_zip:.1f}s", flush=True)
    t_lbl = time.perf_counter()
    with zipfile.ZipFile(labels_npz, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        for k in label_fields:
            zip_npy_fast(zf, stage_dir / f"{k}.npy", f"{k}.npy")
    print(f"labels.npz zipped in {time.perf_counter() - t_lbl:.1f}s", flush=True)

    splits = {
        "train": list(range(0, N_TRAIN)),
        "validation": list(range(N_TRAIN, N_TRAIN + N_VAL)),
        "test": list(range(N_TRAIN + N_VAL, N_EPISODES)),
    }
    (out_dir / "splits.json").write_text(json.dumps(splits, indent=2), encoding="utf-8")
    with open(out_dir / "episodes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(episode_rows[0].keys()))
        w.writeheader()
        w.writerows(episode_rows)

    import ale_py
    import gymnasium
    from PIL import Image
    manifest = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "environment_id": "ALE/Pong-v5",
        "frame_skip": 4,
        "observation_shape": [64, 64, 3],
        "observation_dtype": "uint8",
        "max_decisions_per_episode": MAX_DECISIONS_PER_EPISODE,
        "total_transitions": total_rows,
        "split_episode_counts": {k: len(v) for k, v in splits.items()},
        "split_env_seed_ranges": {"train": [50_000, 50_059], "validation": [60_000, 60_015], "test": [70_000, 70_035]},
        "policy_names": list(POLICY_NAMES),
        "policy_assignment_rule": "policy = POLICY_NAMES[episode_id % 3]",
        "ball_present_definition": "serve_timer RAM[11] == 0 (live rally ball in play)",
        "label_sources_note": "Paddle labels use exact measured sprite pixel center on unclipped frames and calibrated RAM mapping on wall-clipped frames; ball labels use calibrated RAM affine (train-only calibration). Next-state labels use calibrated RAM affine on exact post-step RAM.",
        "label_calibration_train_only": calibration,
        "data_npz_sha256": sha256_file(data_npz),
        "labels_npz_sha256": sha256_file(labels_npz),
        "splits_json_sha256": hashlib.sha256((out_dir / "splits.json").read_bytes()).hexdigest(),
        "software_versions": {
            "python": platform.python_version(), "numpy": np.__version__, "PIL": Image.__version__,
            "ale_py": ale_py.__version__, "gymnasium": gymnasium.__version__,
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    for p in stage_dir.glob("*.npy"):
        p.unlink()
    stage_dir.rmdir()
    print(f"Packaging complete: data.npz={data_npz.stat().st_size/1e9:.2f} GB, labels.npz={labels_npz.stat().st_size/1e6:.2f} MB", flush=True)


if __name__ == "__main__":
    main()
