"""Phase B validation-only calibration on Pong (validation seeds [101,102,103] ONLY)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from environments.worker_client import WorkerClient
from gar.core.agent import GAR1
from gar.core.config import load_config
from experiments.run_train import SwitchSchedule, load_or_generate_shared_warmup
from experiments.utils import sha256_file, set_global_seeds, write_yaml

VALIDATION_SEEDS = [101, 102, 103]


def measure_stream(cfg: dict, seed: int, schedule: str, max_post_warm_decisions: int = 20000,
                   device: str = "cuda", time_budget_s: float = 900.0) -> dict:
    set_global_seeds(seed)
    results_root = REPO_ROOT / "results"
    env_cfg = {
        "frame_skip": 4, "mario_reward": "env", "mario_score_reward_scale": 0.01,
        "maze_id": cfg["env"]["maze_id"], "mario_env_id": cfg["env"]["mario_env_id"],
        "maze_layout_mode": cfg["env"]["maze_layout_mode"],
    }
    warm, warm_sha, _, _ = load_or_generate_shared_warmup("pong", env_cfg, seed, results_root)
    client = WorkerClient("pong", config=env_cfg, timeout=60.0)
    try:
        agent = GAR1(cfg, action_dim=int(client.metadata["action_dim"]), device=device, seed=seed)
        agent.run_shared_warmup(warm)
        r = client.reset(seed=seed + 500000)
        obs = r["agent"]["rgb"]
        sm = SwitchSchedule(schedule, seed, "pong")
        cur_perm, _ = sm.perm_at(2000, 4)
        client.set_perm(cur_perm)
        s_t_list, s_fast_list, d1_list, lev_list = [], [], [], []
        switch_sfast: list[dict] = []
        last_chapter = 0
        t0 = time.perf_counter()
        steps_done = 0
        while steps_done < max_post_warm_decisions and (time.perf_counter() - t0) < time_budget_s:
            total_dec = 2000 + steps_done
            perm, _ = sm.perm_at(total_dec, 4)
            if perm != cur_perm:
                client.set_perm(perm)
                cur_perm = perm
            a = agent.act(obs)
            st = client.step(a)
            ap, sc = st["agent"], st["scorer"]
            agent.observe(float(ap["reward"]), ap["rgb"], bool(ap["terminated"]), bool(ap["truncated"]))
            tel = agent.last_telemetry
            s_t_list.append(tel["s_t"]); s_fast_list.append(tel["s_fast"])
            d1_list.append(tel["d1"]); lev_list.append(tel["lev"])
            if tel["chapter"] != last_chapter:
                last_chapter = tel["chapter"]
            if schedule == "aba_switch" and sm.t1 is not None and abs(total_dec - sm.t1) <= 200:
                switch_sfast.append({"total_decision_step": total_dec, "s_fast": tel["s_fast"], "mode": tel["mode"]})
            if ap["terminated"] or ap["truncated"]:
                agent.end_episode()
                r = client.reset(seed=seed + 500000 + steps_done)
                obs = r["agent"]["rgb"]
            else:
                obs = ap["rgb"]
            steps_done += 1

        def stats(x):
            arr = np.asarray(x, dtype=np.float64)
            qs = np.percentile(arr, [50, 90, 95, 99, 99.5]).tolist()
            return {"mean": float(arr.mean()), "std": float(arr.std()), "p50": qs[0], "p90": qs[1],
                    "p95": qs[2], "p99": qs[3], "p99_5": qs[4], "max": float(arr.max())}

        return {
            "seed": seed, "schedule": schedule, "steps": steps_done,
            "s_t": stats(s_t_list), "s_fast": stats(s_fast_list),
            "d1_p50_p90_p95": np.percentile(d1_list, [50, 90, 95]).tolist(),
            "lev_p50_p90_p95": np.percentile(lev_list, [50, 90, 95]).tolist(),
            "surprise_time_pct": agent.surprise_steps / max(steps_done, 1) * 100.0,
            "surprise_openings": agent.surprise_openings, "chapters": agent.chapter_tags,
            "switch_s_fast_trace": switch_sfast,
        }
    finally:
        client.close()


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    p.add_argument("--time-budget-min", type=float, default=60.0)
    p.add_argument("--out-yaml", default=str(REPO_ROOT / "configs" / "gar1_v1_frozen.yaml"))
    args = p.parse_args()

    base_cfg = load_config()
    t_start = time.perf_counter()
    out_dir = REPO_ROOT / "results" / "phase_b_calibration"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Step 1 & 2: measure distributions on stationary and aba_switch validation streams only.
    measurements = []
    for seed in VALIDATION_SEEDS:
        for sched in ("stationary", "aba_switch"):
            m = measure_stream(base_cfg, seed, sched, max_post_warm_decisions=20000,
                               device=args.device, time_budget_s=900.0)
            measurements.append(m)
            (out_dir / f"dist_s{seed}_{sched}.json").write_text(json.dumps(m, indent=2))
            if (time.perf_counter() - t_start) > args.time_budget_min * 60 * 0.45:
                break

    # Pre-declared <=8 grid: 4 (open, close) pairs x 2 tau_close candidates.
    sfast_p99_5 = float(np.median([m["s_fast"]["p99_5"] for m in measurements if m["schedule"] == "stationary"]))
    sfast_p99 = float(np.median([m["s_fast"]["p99"] for m in measurements if m["schedule"] == "stationary"]))
    d1_p50 = float(np.median([m["d1_p50_p90_p95"][0] for m in measurements]))
    open_cands = [2.5, max(2.6, round(sfast_p99_5, 2))]
    close_cands = [1.4, max(1.1, round(sfast_p99, 2) * 0.65)]
    tau_cands = [0.1, max(0.02, round(d1_p50 * 0.5, 4))]
    grid = []
    for oi, o in enumerate(open_cands):
        for ci, c in enumerate(close_cands):
            for ti, tc in enumerate(tau_cands):
                if len(grid) < 8:
                    grid.append({"open_thresh": float(o), "close_thresh": float(min(c, o - 0.1)), "tau_close": float(tc)})
    # Ensure default (2.5, 1.4, tau=0.1) is explicitly candidate 0.
    grid[0] = {"open_thresh": 2.5, "close_thresh": 1.4, "tau_close": 0.1}
    (out_dir / "pre_declared_grid.json").write_text(json.dumps(grid, indent=2))

    # Grid evaluation is run via run_single on validation seeds only; keep Phase B bounded by wall clock.
    results = []
    for gi, cand in enumerate(grid):
        if (time.perf_counter() - t_start) > args.time_budget_min * 60:
            break
        arm_scores = []
        for seed in VALIDATION_SEEDS:
            # Stationary false-alarm screen via short live validation run (<= 15k decisions each).
            m = measure_stream({**base_cfg, "referee": {**base_cfg["referee"], **cand}} if False else _apply_cand(base_cfg, cand),
                               seed, "stationary", max_post_warm_decisions=12000, device=args.device, time_budget_s=600.0)
            arm_scores.append(m)
        mean_false_pct = float(np.mean([r["surprise_time_pct"] for r in arm_scores]))
        results.append({"cand": cand, "mean_stationary_surprise_pct": mean_false_pct, "runs": arm_scores})

    valid = [r for r in results if r["mean_stationary_surprise_pct"] < 2.0]
    chosen = (min(valid, key=lambda r: r["mean_stationary_surprise_pct"]) if valid
              else {"cand": {"open_thresh": 2.5, "close_thresh": 1.4, "tau_close": 0.1}})
    frozen_cfg = _apply_cand(base_cfg, chosen["cand"])
    write_yaml(args.out_yaml, frozen_cfg)
    digest = sha256_file(args.out_yaml)
    (out_dir / "calibration_summary.json").write_text(json.dumps({
        "grid": grid, "results": results, "chosen": chosen, "frozen_sha256": digest,
        "validation_seeds_only": VALIDATION_SEEDS, "elapsed_min": (time.perf_counter() - t_start) / 60.0,
    }, indent=2))
    print(json.dumps({"chosen": chosen, "frozen_sha256": digest}, indent=2))
    return 0


def _apply_cand(cfg: dict, cand: dict) -> dict:
    out = json.loads(json.dumps(cfg))
    out["referee"]["open_thresh"] = cand["open_thresh"]
    out["referee"]["close_thresh"] = cand["close_thresh"]
    out["policy"]["tau_close"] = cand["tau_close"]
    return out


if __name__ == "__main__":
    raise SystemExit(main())
