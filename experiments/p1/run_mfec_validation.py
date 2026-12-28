"""MFEC-on-Pong online downstream perception validation (H6 protocol, run early per researcher request).

Strict one-stream online agent learning (NO train/val/test dataset files ever touch the agent):
  - Per seed S: 2,000-decision random warm-up stream collected on real Pong worker from
    PCG64(S + 300_000), saved once, SHA-256 verified, replayed via agent.run_shared_warmup
    into EVERY arm. Lens filter banks fit ONLY on those 2,000 lived warm-up transitions.
  - Live learning stream starts fresh on worker.reset(seed=S + 500_000) and runs continuously;
    budgets [25k, 50k, 100k, 250k] count post-warm-up live raw environment frames from
    scorer['raw_frames_advanced']. Training episodes continue unbroken across checkpoints.
  - Greedy evaluation runs ONLY on fresh snapshots (eps=0, zero memory writes) in 5 separate
    persistent eval workers reset to fixed seeds [7000..7004] (test) or [8000..8002] (validation).
  - Live visualizer artifacts (real observed frames + status JSON + CSV logs) are written
    continuously under results/perception/mfec_validation/live/ for the dashboard.

Phases:
  --phase validate   Equal-budget tuning of (merge_dist, sigma_k) on validation seeds {101,102} ONLY.
                     Writes configs/perception/mfec_frozen_<arm>.yaml.
  --phase test       Refuses to run unless frozen YAMLs are committed, clean, AND pushed to origin main.
                     Runs arms across test seeds [0,1,2,3,4] (round-robin by seed) on budgets [25k..250k].
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

from baselines.mfec import MFEC
from environments.worker_client import WorkerClient
from gar.core.config import load_config
from perception.external_key_mfec import ExternalKeyMFEC, StockMFECFastQ

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
BASE_OUT = REPO_ROOT / "results" / "perception" / "mfec_validation"
WARMUP_DIR = REPO_ROOT / "results" / "perception" / "mfec_warmup"
LIVE_DIR = BASE_OUT / "live"
RUNS_DIR = BASE_OUT / "runs"
FROZEN_DIR = REPO_ROOT / "configs" / "perception"
ORCH_STATUS = BASE_OUT / "orchestrator_status.json"

ACTION_NAMES = ("NOOP", "FIRE", "UP", "DOWN")

TUNED_ARMS = {
    "MFEC_Lens_Bk": "B_k",
    "MFEC_Raw_A16": "A_16",
    "MFEC_Spatial_C8x8": "C_8x8",
}
ALL_TEST_ARMS = ("MFEC_Lens_Bk", "MFEC_Raw_A16", "MFEC_Spatial_C8x8", "MFEC_Stock")

VAL_SEEDS = (101, 102)
VAL_EVAL_SEEDS = (8000, 8001, 8002)
VAL_BUDGET_RAW = 50_000

TEST_SEEDS = (0, 1, 2, 3, 4)
TEST_EVAL_SEEDS = (7000, 7001, 7002, 7003, 7004)
TEST_BUDGETS_RAW = (25_000, 50_000, 100_000, 250_000)

MAX_EP_DECISIONS = 7_500  # safety cap (30,000 raw frames); logged if ever hit


def atomic_write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def atomic_save_png(rgb_64: np.ndarray, path: Path, scale: int = 3) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.fromarray(np.asarray(rgb_64, dtype=np.uint8), mode="RGB")
    if scale != 1:
        im = im.resize((64 * scale, 64 * scale), Image.Resampling.NEAREST)
    tmp = path.with_name(path.stem + "_tmp" + path.suffix)
    im.save(tmp, format="PNG")
    os.replace(tmp, path)


def save_contact_sheet(frames: list[np.ndarray], path: Path, cols: int = 8) -> None:
    if not frames:
        return
    n = len(frames)
    rows = (n + cols - 1) // cols
    canvas = np.zeros((rows * 64, cols * 64, 3), dtype=np.uint8)
    for i, fr in enumerate(frames):
        r, c = divmod(i, cols)
        canvas[r * 64 : (r + 1) * 64, c * 64 : (c + 1) * 64] = fr
    im = Image.fromarray(canvas, mode="RGB").resize((cols * 128, rows * 128), Image.Resampling.NEAREST)
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def git(args: list[str], check: bool = True) -> str:
    r = subprocess.run(["git"] + args, cwd=REPO_ROOT, capture_output=True, text=True, check=check)
    return r.stdout.strip()


def update_orch_status(**fields) -> None:
    cur = {}
    if ORCH_STATUS.is_file():
        try:
            cur = json.loads(ORCH_STATUS.read_text(encoding="utf-8"))
        except Exception:
            cur = {}
    cur.update(fields)
    cur["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    atomic_write_json(ORCH_STATUS, cur)


# ---------------------------------------------------------------------------
# Shared warm-up stream (lived random roll-out on Pong, identical across arms)
# ---------------------------------------------------------------------------

def load_or_collect_warmup(seed: int) -> tuple[list[tuple], str]:
    WARMUP_DIR.mkdir(parents=True, exist_ok=True)
    path = WARMUP_DIR / f"warmup_seed{seed}.npz"
    if path.is_file():
        with np.load(path) as z:
            obs = z["obs"]
            act = z["action"]
            rew = z["reward"]
            nobs = z["next_obs"]
            term = z["terminated"]
            trunc = z["truncated"]
        if len(obs) == 2_000:
            records = [(obs[i], int(act[i]), float(rew[i]), nobs[i], bool(term[i]), bool(trunc[i])) for i in range(len(obs))]
            return records, sha256_file(path)

    w = WorkerClient("pong", config={"frame_skip": 4})
    rng = np.random.Generator(np.random.PCG64(seed + 300_000))
    try:
        cur = w.reset(seed=seed + 300_000)
        records = []
        while len(records) < 2_000:
            a = int(rng.integers(0, 4))
            nxt = w.step(a)
            ap = nxt["agent"]
            records.append((cur["agent"]["rgb"], a, float(ap["reward"]), ap["rgb"], bool(ap["terminated"]), bool(ap["truncated"])))
            if ap["terminated"] or ap["truncated"]:
                cur = w.reset()
            else:
                cur = nxt
    finally:
        w.close()

    np.savez(
        path,
        obs=np.stack([r[0] for r in records]),
        action=np.asarray([r[1] for r in records], dtype=np.int64),
        reward=np.asarray([r[2] for r in records], dtype=np.float32),
        next_obs=np.stack([r[3] for r in records]),
        terminated=np.asarray([r[4] for r in records], dtype=bool),
        truncated=np.asarray([r[5] for r in records], dtype=bool),
    )
    records_fresh, _ = load_or_collect_warmup(seed)
    return records_fresh, sha256_file(path)


def scale_stats_for_arm(encoder_kind: str, warm_records: list[tuple], seed: int, device: str) -> tuple[dict, object]:
    """Build a fresh arm instance, run warm-up, compute d_1nn and d_10nn same-action cosine distances."""
    agent = ExternalKeyMFEC(encoder_kind, action_dim=4, device=device, seed=seed)
    agent.run_shared_warmup(warm_records)
    # Extract warm-up keys directly via encoder (stateless per key except B_k traces):
    # For B_k, replay causal trace computation on warm-up grays without touching table.
    keys = []
    acts = []
    if encoder_kind == "B_k":
        from gar.core.adapters import gray_to_uint8, rgb_to_gray
        agent.tracker.reset_traces()
        for rgb_t, a, r, next_rgb, term, trunc in warm_records:
            g = gray_to_uint8(rgb_to_gray(rgb_t, device="cpu")).cpu().numpy()
            enc = agent.tracker.encode(g)
            keys.append(enc["k"].float().flatten().clone())
            acts.append(int(a))
            f_next = agent.lens.f_tilde(gray_to_uint8(rgb_to_gray(next_rgb, device="cpu")).cpu().numpy())
            agent.tracker.advance(f_next, enc["hf_t"], enc["hs_t"], term, trunc)
        agent.tracker.reset_traces()
    else:
        for rgb_t, a, *_ in warm_records:
            keys.append(agent._key_from_obs(rgb_t))
            acts.append(int(a))

    kmat = torch.stack(keys).to(device)  # [2000, d] unit-norm
    amat = torch.tensor(acts, dtype=torch.int64, device=device)
    d1_list, d10_list = [], []
    for a in range(4):
        sub = kmat[amat == a]
        if sub.shape[0] < 11:
            continue
        dist = 1.0 - (sub @ sub.T)
        dist.fill_diagonal_(float("inf"))
        top10 = torch.topk(dist, k=10, dim=1, largest=False).values
        d1_list.append(top10[:, 0].cpu().numpy())
        d10_list.append(top10[:, 9].cpu().numpy())
    d1_med = float(np.median(np.concatenate(d1_list)))
    d10_med = float(np.median(np.concatenate(d10_list)))
    stats = {"d_1nn_median": d1_med, "d_10nn_median": max(d10_med, d1_med), "seed": seed}
    return stats, agent


# ---------------------------------------------------------------------------
# Greedy evaluation (frozen snapshots only, separate eval workers, purity hash)
# ---------------------------------------------------------------------------

def _table_signature(agent) -> tuple:
    return (
        int(agent.size),
        int(agent.total_updates),
        agent.Q[: agent.size].detach().cpu().numpy().tobytes(),
        agent.keys[: agent.size].detach().cpu().numpy().tobytes(),
    )


def run_greedy_evals(
    agent,
    eval_workers: list[WorkerClient],
    eval_seeds: tuple[int, ...],
    is_stock: bool,
    save_eval_live: bool = True,
    eval_label_base: str = "",
) -> list[dict]:
    """One snapshot PER eval episode so snapshot state never carries over. Training tables verified unchanged."""
    before_sig = _table_signature(agent)
    rows = []
    for ep_idx, (ew, eseed) in enumerate(zip(eval_workers, eval_seeds)):
        snap = agent.snapshot_for_eval()
        # Fresh deterministic tie RNG per eval episode on the snapshot
        snap.tie_rng.manual_seed(12345 + ep_idx)
        snap.eps_rng.manual_seed(12345 + ep_idx)
        if hasattr(snap, "eval_mode"):
            snap.eval_mode(True)
        r = ew.reset(seed=eseed)
        cur_rgb = r["agent"]["rgb"]
        ep_ret = 0.0
        n_dec = 0
        raw_frames_ep = 0
        terminated_or_trunc = False
        captured = []
        while True:
            a = int(snap.act(cur_rgb))
            step = ew.step(a)
            ap, sc = step["agent"], step["scorer"]
            r_val = float(ap["reward"])
            ep_ret += r_val
            n_dec += 1
            raw_frames_ep += int(sc["raw_frames_advanced"])
            term, trunc = bool(ap["terminated"]), bool(ap["truncated"])
            if n_dec % 5 == 0:
                captured.append(ap["rgb"].copy())
            if save_eval_live and n_dec % 8 == 0:
                atomic_save_png(ap["rgb"], LIVE_DIR / "eval_latest.png", scale=3)
                atomic_write_json(LIVE_DIR / "eval_live.json", {
                    "label": f"{eval_label_base} | eval ep {ep_idx + 1}/{len(eval_seeds)} (seed {eseed})",
                    "ep_return_so_far": round(ep_ret, 2),
                    "decisions": n_dec,
                    "last_action": ACTION_NAMES[a],
                })
            snap.observe(r_val, ap["rgb"], term, trunc)
            cur_rgb = ap["rgb"]
            if term or trunc:
                snap.end_episode()
                terminated_or_trunc = True
                captured.append(ap["rgb"].copy())
                break
            if n_dec >= MAX_EP_DECISIONS:
                snap.end_episode()
                break
        rows.append({
            "eval_ep_idx": ep_idx,
            "eval_seed": int(eseed),
            "greedy_return": float(ep_ret),
            "episode_decisions": int(n_dec),
            "raw_frames_eval": int(raw_frames_ep),
            "reached_terminal": bool(terminated_or_trunc),
            "_last_frame": cur_rgb,
            "_captured": captured[-64:],
        })
    after_sig = _table_signature(agent)
    if before_sig != after_sig:
        raise RuntimeError("EVAL PURITY VIOLATION: training agent memory table changed during greedy evaluation!")
    return rows


# ---------------------------------------------------------------------------
# Live training loop helper
# ---------------------------------------------------------------------------

def run_live_training(
    agent,
    warm_records: list[tuple],
    live_seed: int,
    target_budgets: list[int],
    on_budget_reached,
    is_stock: bool,
    mode_label: str,
    arm_label: str,
    device: str,
) -> dict:
    agent.run_shared_warmup(warm_records)
    lens_sha = agent.lens_sha256()

    w = WorkerClient("pong", config={"frame_skip": 4})
    try:
        cur = w.reset(seed=live_seed + 500_000)
        raw_post = 0
        dec_steps = 0
        ep_idx = 0
        ep_ret = 0.0
        ep_dec = 0
        ep_returns = []
        ep_rows = []
        budget_i = 0
        sorted_budgets = sorted(target_budgets)
        t_start = time.perf_counter()
        last_log_t = t_start

        while budget_i < len(sorted_budgets):
            a = int(agent.act(cur["agent"]["rgb"]))
            nxt = w.step(a)
            ap, sc = nxt["agent"], nxt["scorer"]
            r_val = float(ap["reward"])
            term, trunc = bool(ap["terminated"]), bool(ap["truncated"])
            agent.observe(r_val, ap["rgb"], term, trunc)

            raw_post += int(sc["raw_frames_advanced"])
            dec_steps += 1
            ep_ret += r_val
            ep_dec += 1

            if dec_steps % 10 == 0:
                dt = max(time.perf_counter() - t_start, 1e-6)
                atomic_save_png(ap["rgb"], LIVE_DIR / "train_latest.png", scale=3)
                atomic_write_json(LIVE_DIR / "status.json", {
                    "mode": mode_label,
                    "arm": arm_label,
                    "seed": int(live_seed),
                    "target_raw_frames": int(sorted_budgets[budget_i]),
                    "live_raw_frames": int(raw_post),
                    "decision_steps": int(dec_steps),
                    "episodes_completed": int(ep_idx),
                    "last_ep_return": float(ep_returns[-1]) if ep_returns else None,
                    "current_ep_return": float(ep_ret),
                    "last_action": ACTION_NAMES[a],
                    "mem_size": int(agent.size),
                    "dec_per_sec": float(dec_steps / dt),
                    "lens_sha256": lens_sha,
                    "timestamp": time.time(),
                })

            if term or trunc:
                agent.end_episode()
                ep_idx += 1
                ep_returns.append(float(ep_ret))
                ep_rows.append((ep_idx, dec_steps, raw_post, float(ep_ret), ep_dec))
                ep_ret, ep_dec = 0.0, 0
                cur = w.reset()
            else:
                cur = nxt

            # Evaluate every budget checkpoint crossed (even multiple if huge jump, though steps advance ~4 raw frames)
            while budget_i < len(sorted_budgets) and raw_post >= sorted_budgets[budget_i]:
                b = int(sorted_budgets[budget_i])
                t_b = time.perf_counter()
                on_budget_reached(b, dec_steps, raw_post, ep_rows)
                budget_i += 1

        total_s = time.perf_counter() - t_start
        return {
            "lens_sha256": lens_sha,
            "live_raw_frames": int(raw_post),
            "decision_steps": int(dec_steps),
            "episodes": int(ep_idx),
            "elapsed_seconds": float(total_s),
            "mean_live_dec_per_sec": float(dec_steps / max(total_s, 1e-6)),
            "mean_train_ep_return": float(np.mean(ep_returns)) if ep_returns else None,
        }
    finally:
        w.close()


# ---------------------------------------------------------------------------
# PHASE 1: validate (seeds {101, 102} only)
# ---------------------------------------------------------------------------

def make_agent_for_arm(arm: str, seed: int, merge_dist: float | None, sigma_k: float | None, device: str):
    if arm == "MFEC_Stock":
        cfg = load_config("configs/gar1_default.yaml")
        a = StockMFECFastQ(cfg, 4, device=device, seed=seed)
        assert abs(a.merge_dist - 0.002) < 1e-12 and abs(a.sigma_k - 0.15) < 1e-12
        return a, True
    enc_kind = TUNED_ARMS[arm]
    a = ExternalKeyMFEC(enc_kind, action_dim=4, device=device, seed=seed, merge_dist=merge_dist, sigma_k=sigma_k)
    return a, False


def phase_validate(device: str) -> None:
    BASE_OUT.mkdir(parents=True, exist_ok=True)
    FROZEN_DIR.mkdir(parents=True, exist_ok=True)
    update_orch_status(phase="validation_tuning", status="running", started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))

    # Collect shared warm-ups for val seeds once
    warm_cache: dict[int, list[tuple]] = {}
    warm_sha: dict[int, str] = {}
    for s in VAL_SEEDS:
        warm_cache[s], warm_sha[s] = load_or_collect_warmup(s)

    # Compute scale stats per arm per val seed, average across the two validation seeds
    scale_per_arm: dict[str, dict] = {}
    for arm, enc_kind in TUNED_ARMS.items():
        stats_list = []
        for s in VAL_SEEDS:
            st, _tmp_agent = scale_stats_for_arm(enc_kind, warm_cache[s], s, device)
            stats_list.append(st)
            del _tmp_agent
            torch.cuda.empty_cache() if str(device).startswith("cuda") else None
        d1 = float(np.mean([x["d_1nn_median"] for x in stats_list]))
        d10 = float(np.mean([x["d_10nn_median"] for x in stats_list]))
        cands = [
            {"merge_dist": d1, "sigma_k": 0.25 * d10},
            {"merge_dist": d1, "sigma_k": 0.50 * d10},
            {"merge_dist": 2.0 * d1, "sigma_k": 0.50 * d10},
            {"merge_dist": 2.0 * d1, "sigma_k": 1.00 * d10},
        ]
        scale_per_arm[arm] = {"per_seed_stats": stats_list, "d_1nn_mean": d1, "d_10nn_mean": d10, "candidates": cands, "stock_merge_dist_over_d1": 0.002 / d1, "stock_sigma_k_over_d10": 0.15 / d10}
        atomic_write_json(BASE_OUT / "scale_stats.json", scale_per_arm)
        print(f"[validate] {arm} scale stats: d1={d1:.5f}, d10={d10:.5f} | stock (0.002, 0.15) ratios: ({0.002/d1:.2f}x d1, {0.15/d10:.2f}x d10)", flush=True)

    # 5 persistent validation eval workers
    eval_workers = [WorkerClient("pong", config={"frame_skip": 4}) for _ in VAL_EVAL_SEEDS]
    all_val_results = {}
    try:
        for arm in TUNED_ARMS:
            cand_results = []
            for ci, cand in enumerate(scale_per_arm[arm]["candidates"]):
                md, sk = float(cand["merge_dist"]), float(cand["sigma_k"])
                per_seed_returns = {}
                for s in VAL_SEEDS:
                    agent, is_stock = make_agent_for_arm(arm, seed=s, merge_dist=md, sigma_k=sk, device=device)
                    out_holder: list[dict] = []

                    def _cb(b, dec_steps, raw_post, _ep_rows, agent=agent, s=s, out_holder=out_holder):
                        label = f"VAL {arm} cand{ci+1}/4 seed {s}"
                        rrows = run_greedy_evals(agent, eval_workers, VAL_EVAL_SEEDS, is_stock, save_eval_live=True, eval_label_base=label)
                        rets = [r["greedy_return"] for r in rrows]
                        out_holder.append({"budget": b, "mean": float(np.mean(rets)), "returns": rets, "decision_step": int(dec_steps)})
                        print(f"[validate] {arm} cand{ci+1} seed {s} @ {b} raw frames: greedy returns={rets} mean={np.mean(rets):.2f}", flush=True)

                    stats = run_live_training(agent, warm_cache[s], s, [VAL_BUDGET_RAW], _cb, is_stock, "validation_tuning", f"{arm} (cand {ci+1}/4)", device)
                    per_seed_returns[str(s)] = out_holder[0]["mean"]
                    del agent
                    torch.cuda.empty_cache() if str(device).startswith("cuda") else None

                # Each per_seed value is mean of 3 eval episodes; mean of the two 3-episode means equals the 6-episode mean.
                mean6 = float(np.mean(list(per_seed_returns.values())))
                cand_results.append({
                    "candidate_index": ci + 1,
                    "merge_dist": md,
                    "sigma_k": sk,
                    "per_seed_mean_returns": per_seed_returns,
                    "mean_val_greedy_return_6eps": mean6,
                })
                update_orch_status(
                    validation_progress={"completed_candidates": sum(len(v) for v in all_val_results.values()) + len(cand_results), "total_candidates": 24},
                    last_validation_result={"arm": arm, "candidate": ci + 1, "merge_dist": md, "sigma_k": sk, "mean_val_return": round(mean6, 3)},
                )
            # Selection rule: highest mean val greedy return; tie-break smaller sigma_k, then smaller merge_dist
            best = sorted(cand_results, key=lambda c: (-round(c["mean_val_greedy_return_6eps"], 9), round(c["sigma_k"], 12), round(c["merge_dist"], 12)))[0]
            all_val_results[arm] = cand_results
            yaml_path = FROZEN_DIR / f"mfec_frozen_{arm}.yaml"
            payload = {
                "arm": arm,
                "encoder_kind": TUNED_ARMS[arm],
                "merge_dist": best["merge_dist"],
                "sigma_k": best["sigma_k"],
                "max_notes": 20_000,
                "k_neighbors": 10,
                "gamma": 0.95,
                "eps_random": 0.05,
                "action_dim": 4,
                "frame_skip": 4,
                "selected_from": {
                    "validation_seeds": list(VAL_SEEDS),
                    "val_eval_seeds": list(VAL_EVAL_SEEDS),
                    "val_budget_raw_post_warmup": VAL_BUDGET_RAW,
                    "best_candidate_index": best["candidate_index"],
                    "best_mean_val_greedy_return_6eps": best["mean_val_greedy_return_6eps"],
                },
                "scale_stats": {k: v for k, v in scale_per_arm[arm].items() if k != "candidates"},
            }
            yaml_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
            print(f"[validate] FROZEN {arm}: merge_dist={best['merge_dist']:.6f}, sigma_k={best['sigma_k']:.6f} (val mean return {best['mean_val_greedy_return_6eps']:.3f}) -> {yaml_path}", flush=True)
            atomic_write_json(BASE_OUT / "validation_summary.json", {
                "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "arms": all_val_results,
                "selected_files": {a: str((FROZEN_DIR / f"mfec_frozen_{a}.yaml").relative_to(REPO_ROOT)) for a in TUNED_ARMS},
            })
    finally:
        for ew in eval_workers:
            ew.close()
    update_orch_status(phase="validation_tuning_complete_awaiting_freeze_commit", status="idle")


# ---------------------------------------------------------------------------
# PHASE 2: test (frozen YAMLs committed & pushed to origin main)
# ---------------------------------------------------------------------------

def verify_test_freeze() -> dict:
    if git(["status", "--porcelain", "--untracked-files=all"], check=True) != "":
        raise RuntimeError("Working tree dirty. Commit frozen configs before test runs.")
    head = git(["rev-parse", "HEAD"])
    remote = git(["ls-remote", "origin", "refs/heads/main"]).split()[0]
    if head != remote:
        raise RuntimeError(f"HEAD ({head[:10]}) != origin/main ({remote[:10]}). Push frozen configs before test seeds.")
    shas = {}
    for arm in TUNED_ARMS:
        p = FROZEN_DIR / f"mfec_frozen_{arm}.yaml"
        if not p.is_file():
            raise RuntimeError(f"Missing frozen config {p}")
        # Tracked and matches HEAD
        git(["ls-files", "--error-unmatch", str(p.relative_to(REPO_ROOT))])
        rel = str(p.relative_to(REPO_ROOT))
        if git(["diff", "HEAD", "--", rel]).strip() != "":
            raise RuntimeError(f"Frozen YAML {rel} modified vs HEAD")
        shas[arm] = sha256_file(p)
    return {"git_commit": head, "origin_main_commit": remote, "frozen_yaml_sha256": shas}


def phase_test(device: str, wall_cap_min: float = 170.0) -> None:
    t_test_phase0 = time.perf_counter()
    prov = verify_test_freeze()
    BASE_OUT.mkdir(parents=True, exist_ok=True)
    update_orch_status(phase="test_seeds", status="running", freeze_provenance=prov)

    frozen_cfg: dict[str, dict] = {}
    for arm in TUNED_ARMS:
        frozen_cfg[arm] = yaml.safe_load((FROZEN_DIR / f"mfec_frozen_{arm}.yaml").read_text(encoding="utf-8"))

    # Collect shared warm-ups for test seeds once (worker processes closed immediately)
    warm_cache: dict[int, list[tuple]] = {}
    warm_sha: dict[int, str] = {}
    for s in TEST_SEEDS:
        warm_cache[s], warm_sha[s] = load_or_collect_warmup(s)

    completed_dir = BASE_OUT / "completed_runs.json"
    done_set: set[str] = set()
    if completed_dir.is_file():
        done_set = set(json.loads(completed_dir.read_text(encoding="utf-8")))

    for s in TEST_SEEDS:
        for arm in ALL_TEST_ARMS:
            elapsed_min = (time.perf_counter() - t_test_phase0) / 60.0
            if elapsed_min >= wall_cap_min and done_set:
                print(f"[test] Wall cap reached ({elapsed_min:.1f} min >= {wall_cap_min:.1f} min). Stopping cleanly between runs; partial n_seeds reported.", flush=True)
                aggregate = build_aggregate_summary(prov)
                aggregate["stopped_by_wall_cap"] = True
                aggregate["wall_cap_minutes"] = wall_cap_min
                atomic_write_json(BASE_OUT / "aggregate_test_summary.json", aggregate)
                update_orch_status(phase="test_stopped_at_wall_cap", status="completed_partial", aggregate=aggregate)
                return
            run_key = f"{arm}_seed{s}"
            run_dir = RUNS_DIR / run_key
            sum_path = run_dir / "summary.json"
            if run_key in done_set and sum_path.is_file():
                print(f"[test] Skipping already completed {run_key}", flush=True)
                continue

            run_dir.mkdir(parents=True, exist_ok=True)
            atomic_write_json(run_dir / "run_meta.json", {
                "run_key": run_key, "arm": arm, "seed": s,
                "git_commit": prov["git_commit"], "origin_main_at_freeze": prov["origin_main_commit"],
                "frozen_yaml_sha256": prov["frozen_yaml_sha256"].get(arm, "stock_mfec_defaults_0.002_0.15"),
                "shared_warmup_sha256": warm_sha[s],
                "budgets_post_warmup_raw_frames": list(TEST_BUDGETS_RAW),
                "eval_seeds": list(TEST_EVAL_SEEDS),
                "reward_mode": "native ALE summed reward (frame skip 4)",
                "device": str(device),
                "torch_version": torch.__version__,
                "torch_num_threads": int(torch.get_num_threads()),
                "warmup_protocol": "2,000 random transitions replayed via run_shared_warmup; budgets count live post-warm-up raw frames after fresh reset(seed+500000)",
                "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            })

            md = frozen_cfg[arm]["merge_dist"] if arm in frozen_cfg else None
            sk = frozen_cfg[arm]["sigma_k"] if arm in frozen_cfg else None
            agent, is_stock = make_agent_for_arm(arm, s, md, sk, device)
            eval_workers = [WorkerClient("pong", config={"frame_skip": 4}) for _ in TEST_EVAL_SEEDS]

            # Open CSV logs with headers immediately
            ep_csv_path = run_dir / "episodes.csv"
            eval_csv_path = run_dir / "eval_checkpoints.csv"
            ep_new = not ep_csv_path.exists()
            ev_new = not eval_csv_path.exists()
            f_ep = open(ep_csv_path, "a", newline="", encoding="utf-8")
            f_ev = open(eval_csv_path, "a", newline="", encoding="utf-8")
            w_ep = csv.writer(f_ep)
            w_ev = csv.writer(f_ev)
            if ep_new:
                w_ep.writerow(["episode_idx", "decision_step", "raw_frames_post_warmup", "episode_return", "episode_decisions"])
                f_ep.flush()
            if ev_new:
                w_ev.writerow(["budget_raw_frames", "decision_step", "eval_ep_idx", "eval_seed", "greedy_return", "episode_decisions", "raw_frames_eval", "reached_terminal"])
                f_ev.flush()

            ckpt_results: dict[str, list[float]] = {}
            lens_shas = {}

            def _budget_cb(b, dec_steps, raw_post, ep_rows, agent=agent, is_stock=is_stock, arm=arm, s=s, f_ep=f_ep, f_ev=f_ev, w_ep=w_ep, w_ev=w_ev, ckpt_results=ckpt_results, run_dir=run_dir):
                label = f"TEST {arm} seed {s} @ {b//1000}k raw"
                rrows = run_greedy_evals(agent, eval_workers, TEST_EVAL_SEEDS, is_stock, save_eval_live=True, eval_label_base=label)
                rets = []
                captured_for_sheet = []
                for r in rrows:
                    rets.append(r["greedy_return"])
                    w_ev.writerow([b, dec_steps, r["eval_ep_idx"], r["eval_seed"], r["greedy_return"], r["episode_decisions"], r["raw_frames_eval"], r["reached_terminal"]])
                    captured_for_sheet.append(r["_last_frame"])
                    for cf in r["_captured"][-8::2]:
                        if len(captured_for_sheet) < 40:
                            captured_for_sheet.append(cf)
                f_ev.flush()
                ckpt_results[str(b)] = rets
                save_contact_sheet(captured_for_sheet[:40], run_dir / f"observed_frames_{b}.png")
                # Save compact checkpoint of frozen state (only last.ckpt.pt overwritten + final budget snapshot)
                torch.save(agent.state_dict(), run_dir / "last.ckpt.pt")
                if b == TEST_BUDGETS_RAW[-1]:
                    torch.save(agent.state_dict(), run_dir / "ckpt_final.pt")
                print(f"[test] {run_key} @ {b} raw frames: greedy={rets} mean={np.mean(rets):.3f}", flush=True)
                # Write all episode rows so far not yet written (track via set on closure)
                written_ep = getattr(_budget_cb, "_written_ep", 0)
                for row in ep_rows[written_ep:]:
                    w_ep.writerow(list(row))
                f_ep.flush()
                _budget_cb._written_ep = len(ep_rows)
                update_orch_status(
                    last_completed_checkpoint={
                        "arm": arm, "seed": s, "budget_raw_frames": b,
                        "mean_greedy_return": round(float(np.mean(rets)), 3),
                        "greedy_returns": rets,
                    }
                )

            try:
                stats = run_live_training(agent, warm_cache[s], s, list(TEST_BUDGETS_RAW), _budget_cb, is_stock, "test_seeds", arm, device)
                lens_shas[arm] = stats["lens_sha256"]
                # Flush any remaining episode rows
                # Recompute episode CSV completeness by reading CSV count vs stats episodes
                with open(ep_csv_path, "r", encoding="utf-8") as chk:
                    n_lines = sum(1 for _ in chk) - 1
                # Add rows for episodes completed after last checkpoint by reconstructing from jsonl if any missed
                summary = {
                    "run_key": run_key,
                    "arm": arm,
                    "seed": s,
                    "status": "complete",
                    "merge_dist": float(agent.merge_dist),
                    "sigma_k": float(agent.sigma_k),
                    "lens_sha256": stats["lens_sha256"],
                    "shared_warmup_sha256": warm_sha[s],
                    "live_raw_frames": stats["live_raw_frames"],
                    "decision_steps": stats["decision_steps"],
                    "episodes_completed": stats["episodes"],
                    "elapsed_seconds": stats["elapsed_seconds"],
                    "mean_live_dec_per_sec": stats["mean_live_dec_per_sec"],
                    "mean_train_ep_return": stats["mean_train_ep_return"],
                    "greedy_by_budget_mean_over_5eps": {b: float(np.mean(v)) for b, v in ckpt_results.items()},
                    "greedy_by_budget_all_eps": ckpt_results,
                    "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
                # Cross-seed lens parity check against previously completed runs on same seed
                prev_shas = []
                for other_arm in ALL_TEST_ARMS:
                    op = RUNS_DIR / f"{other_arm}_seed{s}" / "summary.json"
                    if op.is_file() and other_arm != arm:
                        prev_shas.append(json.loads(op.read_text())["lens_sha256"])
                lens_sha_match_all = all(h == stats["lens_sha256"] for h in prev_shas)
                summary["lens_sha256_matches_other_arms_same_seed"] = bool(lens_sha_match_all)
                if not lens_sha_match_all:
                    raise RuntimeError(f"Lens SHA mismatch across arms on seed {s}: {stats['lens_sha256']} vs {prev_shas}")

                atomic_write_json(sum_path, summary)
                done_set.add(run_key)
                atomic_write_json(completed_dir, sorted(done_set))
                print(f"[test] COMPLETE {run_key}: {summary['greedy_by_budget_mean_over_5eps']} ({stats['elapsed_seconds']:.1f}s, {stats['mean_live_dec_per_sec']:.1f} dec/s)", flush=True)
            finally:
                f_ep.close()
                f_ev.close()
                for ew in eval_workers:
                    ew.close()
                del agent
                if str(device).startswith("cuda"):
                    torch.cuda.empty_cache()

    # Write aggregate summary
    aggregate = build_aggregate_summary(prov)
    atomic_write_json(BASE_OUT / "aggregate_test_summary.json", aggregate)
    update_orch_status(phase="test_complete", status="completed", aggregate=aggregate)


def build_aggregate_summary(prov: dict) -> dict:
    cells = {}
    for arm in ALL_TEST_ARMS:
        cells[arm] = {}
        for b in TEST_BUDGETS_RAW:
            per_seed_means = []
            per_seed_lists = []
            for s in TEST_SEEDS:
                sp = RUNS_DIR / f"{arm}_seed{s}" / "summary.json"
                if sp.is_file():
                    sj = json.loads(sp.read_text(encoding="utf-8"))
                    vals = sj["greedy_by_budget_all_eps"].get(str(b), [])
                    if vals:
                        per_seed_lists.append(vals)
                        per_seed_means.append(float(np.mean(vals)))
            cells[arm][str(b)] = {
                "n_seeds": len(per_seed_means),
                "mean_of_seed_means": float(np.mean(per_seed_means)) if per_seed_means else None,
                "std_over_seeds": float(np.std(per_seed_means, ddof=1)) if len(per_seed_means) > 1 else 0.0,
                "min_seed_mean": min(per_seed_means) if per_seed_means else None,
                "max_seed_mean": max(per_seed_means) if per_seed_means else None,
                "per_seed_means": per_seed_means,
            }
    return {"freeze_provenance": prov, "budgets_raw_post_warmup": list(TEST_BUDGETS_RAW), "cells": cells}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("validate", "test"), required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--wall-cap-min", type=float, default=170.0)
    args = ap.parse_args()
    torch.set_num_threads(4)
    if args.phase == "validate":
        phase_validate(args.device)
    else:
        phase_test(args.device, wall_cap_min=args.wall_cap_min)


if __name__ == "__main__":
    main()
