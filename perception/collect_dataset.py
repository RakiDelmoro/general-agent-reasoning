"""Scorer-side Pong dataset collector for milestone P1.

Run with the game worker venv Python (has gymnasium and ale_py):
    .venv-gym/bin/python -m perception.collect_dataset --out-dir results/p1/dataset

This is a DATA COLLECTOR / SCORER, never an agent encoder. It reads simulator RAM and
native screen pixels strictly to (a) steer the documented collection-only policies and
(b) write ground-truth sidecar arrays to `labels.npz` — a separate file from `data.npz`.
Perception encoders and online agents never read `labels.npz` or RAM.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import time
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from environments.pong_worker import make_env

# Exact ALE Pong RAM byte indices, cross-verified against native sprite centroids in Stage 0.
RAM_SERVE_TIMER = 11
RAM_CPU_SCORE = 13
RAM_OUR_SCORE = 14
RAM_CPU_PADDLE_Y = 50
RAM_OUR_PADDLE_Y = 51
RAM_BALL_X = 49
RAM_BALL_Y = 54

N_TRAIN, N_VAL, N_TEST = 60, 16, 36
N_EPISODES = N_TRAIN + N_VAL + N_TEST  # 112
MAX_DECISIONS_PER_EPISODE = 2500
POLICY_NAMES = ("random_uniform", "ball_tracker_noisy", "sweep_hold_mix")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def native_to_px64_u(x_native: np.ndarray) -> np.ndarray:
    return (x_native + 0.5) * (64.0 / 160.0) - 0.5


def native_to_px64_v(y_native: np.ndarray) -> np.ndarray:
    return (y_native + 0.5) * (64.0 / 210.0) - 0.5


def _bg_mask(native: np.ndarray) -> np.ndarray:
    packed = (
        native[..., 0].astype(np.int32) * 65536
        + native[..., 1].astype(np.int32) * 256
        + native[..., 2].astype(np.int32)
    )
    bg_val = np.bincount(packed.ravel()).argmax()
    return packed != bg_val


def detect_ball_sprite_centroid(native: np.ndarray) -> tuple[bool, float, float]:
    """Palette-independent bright-ball detector in court interior; returns (found, cx, cy)."""
    sub = native[34:190, 1:159].astype(np.float32)
    lum = 0.299 * sub[..., 0] + 0.587 * sub[..., 1] + 0.114 * sub[..., 2]
    ys, xs = np.where(lum > 210.0)
    if len(xs) < 2 or len(xs) > 32:
        return False, np.nan, np.nan
    return True, float(xs.mean() + 1), float(ys.mean() + 34)


def detect_paddle_unclipped_centroid(nonbg: np.ndarray, x_lo: int, x_hi: int) -> tuple[bool, float]:
    """Find exact 16-row solid vertical run not touching court walls y=35..188."""
    best_runs: list[np.ndarray] = []
    for x in range(x_lo, x_hi):
        ys = np.where(nonbg[35:188, x])[0] + 35
        if len(ys) < 16:
            continue
        splits = np.where(np.diff(ys) > 1)[0]
        runs = np.split(ys, splits + 1)
        for r in runs:
            if len(r) == 16 and r[0] >= 35 and r[-1] <= 187:
                best_runs.append(r)
    if not best_runs:
        return False, np.nan
    # Average candidate columns (all columns of the same 4-px paddle give identical span)
    centers = np.array([r.mean() for r in best_runs])
    return True, float(np.median(centers))


def choose_action(policy: str, ram_pre: np.ndarray, rng: np.random.Generator, state: dict, eps_noise: float) -> int:
    """Collection-only policies (scorer side only)."""
    if policy == "random_uniform":
        return int(rng.integers(0, 4))
    tracker_a = 0
    in_play = int(ram_pre[RAM_SERVE_TIMER]) == 0
    if in_play:
        ball_y = float(ram_pre[RAM_BALL_Y])
        paddle_y = float(ram_pre[RAM_OUR_PADDLE_Y])
        if ball_y < paddle_y - 4.0:
            tracker_a = 2
        elif ball_y > paddle_y + 4.0:
            tracker_a = 3
        else:
            tracker_a = 0
    if policy == "ball_tracker_noisy":
        if rng.random() < eps_noise:
            return int(rng.integers(0, 4))
        return tracker_a
    if policy == "sweep_hold_mix":
        # Bouts: hold a random discrete action for L ~ UniformInt[8,40]; 25% of bouts are tracker bouts
        if state["bout_remaining"] <= 0:
            state["bout_len"] = int(rng.integers(8, 41))
            state["bout_remaining"] = state["bout_len"]
            state["is_tracker_bout"] = bool(rng.random() < 0.25)
            u = rng.random()
            state["hold_action"] = int(0 if u < 0.25 else (2 if u < 0.50 else (3 if u < 0.75 else 1)))
        state["bout_remaining"] -= 1
        if state["is_tracker_bout"]:
            return tracker_a if rng.random() >= eps_noise else int(rng.integers(0, 4))
        if rng.random() < 0.02:
            return int(rng.integers(0, 4))
        return int(state["hold_action"])
    raise ValueError(f"Unknown policy {policy!r}")


def split_for_episode(ep_idx: int) -> tuple[str, int]:
    if 0 <= ep_idx < N_TRAIN:
        return "train", 50_000 + ep_idx
    if N_TRAIN <= ep_idx < N_TRAIN + N_VAL:
        return "validation", 60_000 + (ep_idx - N_TRAIN)
    if N_TRAIN + N_VAL <= ep_idx < N_EPISODES:
        return "test", 70_000 + (ep_idx - (N_TRAIN + N_VAL))
    raise ValueError(f"ep_idx {ep_idx} out of range 0..{N_EPISODES - 1}")


def calibrate_mapping(calib_rows: list[tuple[float, float]]) -> dict:
    arr = np.asarray(calib_rows, dtype=np.float64)
    if arr.shape[0] < 50:
        raise RuntimeError(f"Too few calibration points: {arr.shape[0]}")
    x, y = arr[:, 0], arr[:, 1]
    A = np.vstack([x, np.ones_like(x)]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = np.abs(A @ coef - y)
    return {
        "slope": float(coef[0]),
        "intercept": float(coef[1]),
        "mae_native_px": float(resid.mean()),
        "p95_abs_err_native_px": float(np.percentile(resid, 95)),
        "n_calibration": int(arr.shape[0]),
        "ram_min": float(x.min()),
        "ram_max": float(x.max()),
    }


def apply_mapping(ram_vals: np.ndarray, cal: dict) -> np.ndarray:
    return cal["slope"] * ram_vals.astype(np.float32) + cal["intercept"]


def zip_npy_fast(zf: zipfile.ZipFile, npy_path: Path, arcname: str) -> None:
    """Write an uncompressed .npy into an open ZipFile in 32 MB chunks (fast on drvfs mounts)."""
    info = zipfile.ZipInfo(arcname)
    info.compress_type = zipfile.ZIP_STORED
    with open(npy_path, "rb") as src, zf.open(info, mode="w", force_zip64=True) as dst:
        import shutil
        shutil.copyfileobj(src, dst, length=32 * 1024 * 1024)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="results/p1/dataset")
    parser.add_argument("--resume", action="store_true", help="Reuse already completed episode shard files")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    shard_dir = out_dir / "episode_shards"
    stage_dir = out_dir / "_memmap_stage"
    shard_dir.mkdir(parents=True, exist_ok=True)
    stage_dir.mkdir(parents=True, exist_ok=True)

    commit_hash = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()

    env, meta = make_env({"frame_skip": 4})
    episode_rows: list[dict] = []
    calib = {k: [] for k in ("ball_x", "ball_y", "our_paddle_y", "cpu_paddle_y")}

    t_start = time.perf_counter()
    for ep_idx in range(N_EPISODES):
        shard_path = shard_dir / f"ep_{ep_idx:03d}.npz"
        split_name, env_seed = split_for_episode(ep_idx)
        policy = POLICY_NAMES[ep_idx % len(POLICY_NAMES)]
        policy_rng = np.random.Generator(np.random.PCG64(200_000_000 + env_seed))
        eps_noise = float(policy_rng.choice([0.05, 0.15])) if policy != "random_uniform" else 0.0

        if args.resume and shard_path.is_file():
            with np.load(shard_path) as z:
                n_rec = int(z["action"].shape[0])
                raw_frames = int(z["raw_frames"].sum())
            episode_rows.append({
                "episode_id": ep_idx, "split": split_name, "policy": policy,
                "env_seed": env_seed, "eps_noise": eps_noise, "decision_steps": n_rec,
                "raw_frames": raw_frames, "reused_shard": True,
            })
            print(f"[resume] ep {ep_idx:3d} ({split_name}, {policy}) reused ({n_rec} steps)", flush=True)
            continue

        obs_t, _ = env.reset(seed=env_seed)
        ale = env.unwrapped.ale
        obs_list, act_list, rew_list, nobs_list, term_list, trunc_list = [], [], [], [], [], []
        step_list = []
        # Ground-truth sidecar fields (kept strictly separate from data arrays)
        lbl_ram = {k: [] for k in ("serve_timer", "cpu_score", "our_score", "cpu_paddle_ram", "our_paddle_ram", "ball_x_ram", "ball_y_ram")}
        nxt_ram = {k: [] for k in ("next_serve_timer", "next_cpu_score", "next_our_score", "next_cpu_paddle_ram", "next_our_paddle_ram", "next_ball_x_ram", "next_ball_y_ram")}
        lbl_native = {k: [] for k in ("ball_x_nat", "ball_y_nat", "our_paddle_y_nat", "cpu_paddle_y_nat")}
        lbl_px_ok = {k: [] for k in ("ball_px_ok", "cpu_paddle_px_ok", "our_paddle_px_ok", "ball_present_px")}
        raw_frames_list = []

        state = {"bout_remaining": 0, "bout_len": 0, "is_tracker_bout": False, "hold_action": 0}
        n_steps = 0
        for t in range(MAX_DECISIONS_PER_EPISODE):
            ram_pre = np.asarray(ale.getRAM(), dtype=np.uint8).copy()
            native_pre = ale.getScreenRGB().copy()

            # Scorer-only sprite detections on native screen at pre-step state s_t
            ball_found, bx_nat, by_nat = detect_ball_sprite_centroid(native_pre)
            nonbg = _bg_mask(native_pre)
            cpu_ok, cpu_y_nat = detect_paddle_unclipped_centroid(nonbg, 15, 20)
            our_ok, our_y_nat = detect_paddle_unclipped_centroid(nonbg, 139, 144)

            # Calibration samples collected ONLY on train episodes (first 12 episodes give thousands of points)
            if split_name == "train" and ep_idx < 12 and len(calib["ball_x"]) < 6000:
                # Require unoccluded full ball sprite (4..12 bright pixels) for calibration fit
                n_bright_court = int(((native_pre[34:190, 1:159].astype(np.float32) @ np.array([0.299, 0.587, 0.114], dtype=np.float32)) > 210.0).sum())
                if ball_found and 4 <= n_bright_court <= 12 and int(ram_pre[RAM_SERVE_TIMER]) == 0:
                    calib["ball_x"].append((float(ram_pre[RAM_BALL_X]), bx_nat))
                    calib["ball_y"].append((float(ram_pre[RAM_BALL_Y]), by_nat))
                if cpu_ok:
                    calib["cpu_paddle_y"].append((float(ram_pre[RAM_CPU_PADDLE_Y]), cpu_y_nat))
                if our_ok:
                    calib["our_paddle_y"].append((float(ram_pre[RAM_OUR_PADDLE_Y]), our_y_nat))

            a_t = choose_action(policy, ram_pre, policy_rng, state, eps_noise)
            next_obs, r_t, term, trunc, sinfo = env.step(a_t)
            ram_post = np.asarray(ale.getRAM(), dtype=np.uint8).copy()
            n_steps += 1
            is_last = bool(term or trunc or n_steps >= MAX_DECISIONS_PER_EPISODE)
            eff_trunc = bool(trunc or (n_steps >= MAX_DECISIONS_PER_EPISODE and not term))

            obs_list.append(obs_t)
            act_list.append(a_t)
            rew_list.append(float(r_t))
            nobs_list.append(next_obs)
            term_list.append(bool(term))
            trunc_list.append(eff_trunc)
            step_list.append(t)
            raw_frames_list.append(int(sinfo["raw_frames_advanced"]))

            lbl_ram["serve_timer"].append(int(ram_pre[RAM_SERVE_TIMER]))
            lbl_ram["cpu_score"].append(int(ram_pre[RAM_CPU_SCORE]))
            lbl_ram["our_score"].append(int(ram_pre[RAM_OUR_SCORE]))
            lbl_ram["cpu_paddle_ram"].append(int(ram_pre[RAM_CPU_PADDLE_Y]))
            lbl_ram["our_paddle_ram"].append(int(ram_pre[RAM_OUR_PADDLE_Y]))
            lbl_ram["ball_x_ram"].append(int(ram_pre[RAM_BALL_X]))
            lbl_ram["ball_y_ram"].append(int(ram_pre[RAM_BALL_Y]))
            lbl_native["ball_x_nat"].append(bx_nat)
            lbl_native["ball_y_nat"].append(by_nat)
            lbl_native["our_paddle_y_nat"].append(our_y_nat)
            lbl_native["cpu_paddle_y_nat"].append(cpu_y_nat)
            lbl_px_ok["ball_px_ok"].append(bool(ball_found))
            lbl_px_ok["cpu_paddle_px_ok"].append(bool(cpu_ok))
            lbl_px_ok["our_paddle_px_ok"].append(bool(our_ok))
            lbl_px_ok["ball_present_px"].append(bool(ball_found))

            nxt_ram["next_serve_timer"].append(int(ram_post[RAM_SERVE_TIMER]))
            nxt_ram["next_cpu_score"].append(int(ram_post[RAM_CPU_SCORE]))
            nxt_ram["next_our_score"].append(int(ram_post[RAM_OUR_SCORE]))
            nxt_ram["next_cpu_paddle_ram"].append(int(ram_post[RAM_CPU_PADDLE_Y]))
            nxt_ram["next_our_paddle_ram"].append(int(ram_post[RAM_OUR_PADDLE_Y]))
            nxt_ram["next_ball_x_ram"].append(int(ram_post[RAM_BALL_X]))
            nxt_ram["next_ball_y_ram"].append(int(ram_post[RAM_BALL_Y]))

            obs_t = next_obs
            if is_last:
                break

        shard_payload = {
            "obs": np.stack(obs_list).astype(np.uint8),
            "action": np.asarray(act_list, dtype=np.int64),
            "reward": np.asarray(rew_list, dtype=np.float32),
            "next_obs": np.stack(nobs_list).astype(np.uint8),
            "terminated": np.asarray(term_list, dtype=bool),
            "truncated": np.asarray(trunc_list, dtype=bool),
            "episode_id": np.full(n_steps, ep_idx, dtype=np.int64),
            "step_in_episode": np.asarray(step_list, dtype=np.int64),
            "raw_frames": np.asarray(raw_frames_list, dtype=np.int64),
            **{k: np.asarray(v, dtype=np.float64) for k, v in lbl_native.items()},
            **{k: np.asarray(v, dtype=np.int64) for k, v in lbl_ram.items()},
            **{k: np.asarray(v, dtype=np.int64) for k, v in nxt_ram.items()},
            **{k: np.asarray(v, dtype=bool) for k, v in lbl_px_ok.items()},
        }
        np.savez(shard_path, **shard_payload)
        episode_rows.append({
            "episode_id": ep_idx, "split": split_name, "policy": policy,
            "env_seed": env_seed, "eps_noise": eps_noise, "decision_steps": n_steps,
            "raw_frames": int(np.sum(raw_frames_list)), "reused_shard": False,
        })
        elapsed = time.perf_counter() - t_start
        print(f"[collect] ep {ep_idx:3d} ({split_name:10s}, {policy:18s}) steps={n_steps:4d} elapsed={elapsed:.1f}s", flush=True)

    env.close()

    # Fit label calibration strictly on train sprite detections
    calibration = {k: calibrate_mapping(v) for k, v in calib.items()}
    for k, cal in calibration.items():
        print(f"calibration {k}: {cal}", flush=True)
        if cal["mae_native_px"] >= 0.5:
            raise RuntimeError(f"Label mapping calibration MAE >= 0.5 native px for {k}: {cal['mae_native_px']:.4f}")

    # Stream memmaps for data.npz and labels.npz without loading gigabytes of frames into RAM
    data_fields = {
        "obs": ("uint8", 4, (64, 64, 3)),
        "next_obs": ("uint8", 4, (64, 64, 3)),
        "action": ("int64", 1, ()),
        "reward": ("float32", 1, ()),
        "terminated": ("bool", 1, ()),
        "truncated": ("bool", 1, ()),
        "episode_id": ("int64", 1, ()),
        "step_in_episode": ("int64", 1, ()),
    }
    total_rows = int(sum(r["decision_steps"] for r in episode_rows))
    data_mm = {k: np.lib.format.open_memmap(stage_dir / f"{k}.npy", mode="w+", dtype=v[0], shape=(total_rows,) + v[2]) for k, v in data_fields.items()}

    label_fields = [
        "ball_present", "vel_valid",
        "ball_x_64", "ball_y_64", "our_paddle_y_64", "cpu_paddle_y_64",
        "next_ball_present", "next_ball_x_64", "next_ball_y_64", "next_our_paddle_y_64", "next_cpu_paddle_y_64",
        "agent_score", "cpu_score", "serve_timer",
        "px_ball_x_64", "px_ball_y_64", "px_ball_detected",
        "px_our_paddle_y_64", "px_our_paddle_ok", "px_cpu_paddle_y_64", "px_cpu_paddle_ok",
        "vx_64", "vy_64",
    ]
    label_mm = {}
    for k in label_fields:
        dtype = "bool" if k in ("ball_present", "next_ball_present", "vel_valid", "px_ball_detected", "px_our_paddle_ok", "px_cpu_paddle_ok") else ("int64" if k in ("agent_score", "cpu_score", "serve_timer") else "float32")
        label_mm[k] = np.lib.format.open_memmap(stage_dir / f"{k}.npy", mode="w+", dtype=dtype, shape=(total_rows,))

    offset = 0
    for r in episode_rows:
        ep_idx = r["episode_id"]
        with np.load(shard_dir / f"ep_{ep_idx:03d}.npz") as z:
            n = z["action"].shape[0]
            sl = slice(offset, offset + n)
            for k in data_fields:
                data_mm[k][sl] = z[k]
            bx = apply_mapping(z["ball_x_ram"], calibration["ball_x"])
            by = apply_mapping(z["ball_y_ram"], calibration["ball_y"])
            oy = apply_mapping(z["our_paddle_ram"], calibration["our_paddle_y"])
            cy = apply_mapping(z["cpu_paddle_ram"], calibration["cpu_paddle_y"])
            ball_present = (z["serve_timer"] == 0)
            bx64 = native_to_px64_u(bx).astype(np.float32)
            by64 = native_to_px64_v(by).astype(np.float32)
            oy64 = native_to_px64_v(oy).astype(np.float32)
            cy64 = native_to_px64_v(cy).astype(np.float32)

            label_mm["ball_x_64"][sl] = bx64
            label_mm["ball_y_64"][sl] = by64
            label_mm["our_paddle_y_64"][sl] = oy64
            label_mm["cpu_paddle_y_64"][sl] = cy64
            label_mm["ball_present"][sl] = ball_present
            # Score labels at state s_t: cumulative exact ALE +1/-1 rewards received strictly before step t
            rew_arr = z["reward"]
            agent_sc = np.concatenate(([0.0], np.cumsum(np.maximum(rew_arr, 0.0))[:-1])).astype(np.int64)
            cpu_sc = np.concatenate(([0.0], np.cumsum(np.maximum(-rew_arr, 0.0))[:-1])).astype(np.int64)
            label_mm["agent_score"][sl] = agent_sc
            label_mm["cpu_score"][sl] = cpu_sc
            label_mm["serve_timer"][sl] = z["serve_timer"]

            # Next-state labels computed directly from exact post-step RAM at s_{t+1}
            next_bx64 = native_to_px64_u(apply_mapping(z["next_ball_x_ram"], calibration["ball_x"])).astype(np.float32)
            next_by64 = native_to_px64_v(apply_mapping(z["next_ball_y_ram"], calibration["ball_y"])).astype(np.float32)
            next_oy64 = native_to_px64_v(apply_mapping(z["next_our_paddle_ram"], calibration["our_paddle_y"])).astype(np.float32)
            next_cy64 = native_to_px64_v(apply_mapping(z["next_cpu_paddle_ram"], calibration["cpu_paddle_y"])).astype(np.float32)
            next_present = (z["next_serve_timer"] == 0)
            label_mm["next_ball_present"][sl] = next_present
            label_mm["next_ball_x_64"][sl] = next_bx64
            label_mm["next_ball_y_64"][sl] = next_by64
            label_mm["next_our_paddle_y_64"][sl] = next_oy64
            label_mm["next_cpu_paddle_y_64"][sl] = next_cy64

            # vx, vy strictly causal from current minus previous position within same episode (evaluation targets only)
            vx = np.zeros(n, dtype=np.float32); vy = np.zeros(n, dtype=np.float32)
            vx[1:] = bx64[1:] - bx64[:-1]; vy[1:] = by64[1:] - by64[:-1]
            vel_valid = np.zeros(n, dtype=bool)
            vel_valid[1:] = ball_present[1:] & ball_present[:-1]
            vx[~vel_valid] = 0.0
            vy[~vel_valid] = 0.0
            label_mm["vx_64"][sl] = vx
            label_mm["vy_64"][sl] = vy
            label_mm["vel_valid"][sl] = vel_valid

            label_mm["px_ball_x_64"][sl] = native_to_px64_u(np.nan_to_num(z["ball_x_nat"], nan=0.0)).astype(np.float32)
            label_mm["px_ball_y_64"][sl] = native_to_px64_v(np.nan_to_num(z["ball_y_nat"], nan=0.0)).astype(np.float32)
            label_mm["px_ball_detected"][sl] = z["ball_px_ok"]
            label_mm["px_our_paddle_y_64"][sl] = native_to_px64_v(np.nan_to_num(z["our_paddle_y_nat"], nan=0.0)).astype(np.float32)
            label_mm["px_our_paddle_ok"][sl] = z["our_paddle_px_ok"]
            label_mm["px_cpu_paddle_y_64"][sl] = native_to_px64_v(np.nan_to_num(z["cpu_paddle_y_nat"], nan=0.0)).astype(np.float32)
            label_mm["px_cpu_paddle_ok"][sl] = z["cpu_paddle_px_ok"]
            offset += n

    for mm in list(data_mm.values()) + list(label_mm.values()):
        mm.flush()
    del data_mm, label_mm

    data_npz = out_dir / "data.npz"
    labels_npz = out_dir / "labels.npz"
    with zipfile.ZipFile(data_npz, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        for k in data_fields:
            zip_npy_fast(zf, stage_dir / f"{k}.npy", f"{k}.npy")
    with zipfile.ZipFile(labels_npz, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        for k in label_fields:
            zip_npy_fast(zf, stage_dir / f"{k}.npy", f"{k}.npy")

    splits = {
        "train": list(range(0, N_TRAIN)),
        "validation": list(range(N_TRAIN, N_TRAIN + N_VAL)),
        "test": list(range(N_TRAIN + N_VAL, N_EPISODES)),
    }
    (out_dir / "splits.json").write_text(json.dumps(splits, indent=2), encoding="utf-8")
    with open(out_dir / "episodes.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(episode_rows[0].keys()))
        writer.writeheader()
        writer.writerows(episode_rows)

    manifest = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": commit_hash,
        "environment_id": "ALE/Pong-v5",
        "worker_metadata": meta,
        "frame_skip": 4,
        "observation_shape": [64, 64, 3],
        "observation_dtype": "uint8",
        "max_decisions_per_episode": MAX_DECISIONS_PER_EPISODE,
        "total_transitions": total_rows,
        "split_episode_counts": {k: len(v) for k, v in splits.items()},
        "split_env_seed_ranges": {"train": [50_000, 50_059], "validation": [60_000, 60_015], "test": [70_000, 70_035]},
        "policy_names": list(POLICY_NAMES),
        "policy_assignment_rule": "policy = POLICY_NAMES[episode_id % 3]",
        "label_ram_bytes": {
            "serve_timer": RAM_SERVE_TIMER, "cpu_score": RAM_CPU_SCORE, "our_score": RAM_OUR_SCORE,
            "cpu_paddle_y": RAM_CPU_PADDLE_Y, "our_paddle_y": RAM_OUR_PADDLE_Y,
            "ball_x": RAM_BALL_X, "ball_y": RAM_BALL_Y,
        },
        "ball_present_definition": "serve_timer RAM[11] == 0 (live rally ball in play; verified visible on screen on 100% of such frames)",
        "label_calibration_train_only": calibration,
        "data_npz_sha256": sha256_file(data_npz),
        "labels_npz_sha256": sha256_file(labels_npz),
        "splits_json_sha256": hashlib.sha256((out_dir / "splits.json").read_bytes()).hexdigest(),
        "software_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "PIL": Image.__version__,
        },
        "note": "Labels live only in labels.npz. data.npz contains only sensory experience arrays. Online agents and encoders never read labels.npz.",
    }
    import ale_py
    import gymnasium
    manifest["software_versions"]["ale_py"] = ale_py.__version__
    manifest["software_versions"]["gymnasium"] = gymnasium.__version__
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Remove staging memmaps to keep results tidy (shard files retained for resumability/audit)
    for p in stage_dir.glob("*.npy"):
        p.unlink()
    stage_dir.rmdir()
    # Hard quality gate: RAM-derived ball_present must agree with independent pixel detection >= 98%
    with np.load(labels_npz) as lz:
        bp = lz["ball_present"]
        px_bp = lz["px_ball_detected"]
        agreement = float((bp == px_bp).mean())
    manifest["ball_present_pixel_agreement"] = agreement
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"ball_present pixel agreement: {agreement:.5f} (n={total_rows})", flush=True)
    if agreement < 0.98:
        raise RuntimeError(f"ball_present label failed >=0.98 pixel agreement gate: {agreement:.4f}")
    print(f"Dataset written: {data_npz} ({data_npz.stat().st_size/1e9:.2f} GB), {labels_npz.name}", flush=True)


if __name__ == "__main__":
    main()
