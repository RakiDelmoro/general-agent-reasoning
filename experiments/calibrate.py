"""Phase B validation-only calibration on Pong.

STRICT SEED FIREWALL: uses validation seeds [101, 102, 103] ONLY and refuses test seeds [0..4].
Pre-declared rules (docs/experiments/phase-b/pre_declaration.md, committed before running):
- Stage 1: default-config stationary distributions of s_t, s_fast, d1, lev on seeds 101..103.
- Stage 2: deterministic 8-candidate grid built from Stage 1 quantiles (formula below, fixed a priori),
  stationary Surprise pre-screen on validation seed 101 only.
- Stage 3: A -> B validation switch streams (validation-only t1 ~ UniformInt[6000, 8000) total decision steps)
  on 3 validation seeds comparing 2 selected Surprise-ON candidates against their paired Surprise-OFF twins
  (only referee.use_surprise_plasticity toggled, chapter tags off; consolidation and tau_close held fixed).
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from gar.core.config import REPO_ROOT, default_config, load_config, validate_config
from gar.core.agent import GAR1
from environments.worker_client import WorkerClient
from experiments.run_train import load_or_generate_shared_warmup
from experiments.utils import (
    git_commit,
    git_dirty,
    sha256_file,
    set_global_seeds,
    write_yaml,
)

VALIDATION_SEEDS = (101, 102, 103)
FORBIDDEN_TEST_SEEDS = frozenset({0, 1, 2, 3, 4})
ACTION_DIM_PONG = 4
PERM_A = [0, 1, 2, 3]
PERM_B = [0, 1, 3, 2]  # reduced UP <-> DOWN swap (indices 2, 3)


def assert_validation_seeds(seeds) -> None:
    bad = [int(s) for s in seeds if int(s) not in VALIDATION_SEEDS]
    if bad:
        raise ValueError(f"Phase B allows only validation seeds {VALIDATION_SEEDS}; refused {bad}")


class ValidationABASchedule:
    """Scorer-only validation switch schedule for Phase B Stage 3.

    Switch 1 at total decision step (INCLUDING 2,000 warm-up) t1 ~ UniformInt[6000, 8000).
    Stage 3 evaluates A -> B recovery during the 5,000 live decisions after t1; Switch 2 (B -> A)
    is not part of Stage 3 and is tested on the pre-registered schedule in Phase C.
    """

    def __init__(self, seed: int):
        self.seed = int(seed)
        rng = np.random.Generator(np.random.PCG64(int(seed) + 100000))
        self.t1 = int(rng.integers(6000, 8000))
        self.t2 = None
        self.swap_pair = (2, 3)

    def perm_at(self, total_decision_step: int, action_dim: int = ACTION_DIM_PONG):
        if int(total_decision_step) < self.t1:
            return list(range(action_dim)), 0
        perm = list(range(action_dim))
        i, j = self.swap_pair
        perm[i], perm[j] = perm[j], perm[i]
        return perm, 1


def build_candidate_grid(q99: float, q995: float, d1_p50: float) -> list[dict[str, Any]]:
    """Deterministic 8-cell grid from Stage 1 quantiles (pre-declared formula)."""
    o0, c0 = 2.5, 1.4
    o2 = float(max(2.8, round(float(q995), 2)))
    o1 = float(max(2.6, round(float(q99), 2)))
    o3 = float(round(1.2 * o2, 2))

    pairs = [
        (o0, c0),
        (o1, float(min(1.4, round(0.55 * o1, 2)))),
        (o2, float(min(max(1.2, round(0.6 * o2, 2)), round(o2 - 0.2, 2)))),
        (o3, float(min(max(1.3, round(0.55 * o3, 2)), round(o3 - 0.2, 2)))),
    ]
    pairs = [(float(o), float(min(c, round(o - 0.2, 2)))) for o, c in pairs]
    tau_default = 0.1
    tau_alt = float(round(float(np.clip(0.5 * float(d1_p50), 0.02, 0.09)), 4))

    grid: list[dict[str, Any]] = []
    for p_idx, (o, c) in enumerate(pairs):
        for tau in (tau_default, tau_alt):
            grid.append({
                "open_thresh": float(o),
                "close_thresh": float(c),
                "tau_close": float(tau),
                "pair_index": int(p_idx),
            })
    # Guarantee candidate 0 is the exact protocol default triple.
    grid[0].update({"open_thresh": 2.5, "close_thresh": 1.4, "tau_close": 0.1})
    for idx, g in enumerate(grid):
        assert g["close_thresh"] < g["open_thresh"], f"Grid {idx} close >= open: {g}"
    return grid


def apply_candidate(base_cfg: dict, cand: dict[str, Any]) -> dict:
    out = copy.deepcopy(base_cfg)
    out["referee"]["open_thresh"] = float(cand["open_thresh"])
    out["referee"]["close_thresh"] = float(cand["close_thresh"])
    out["policy"]["tau_close"] = float(cand["tau_close"])
    validate_config(out)
    return out


def make_no_surprise_twin(cfg_on: dict) -> dict:
    """One-factor twin: toggles ONLY Surprise plasticity (chapter tags held at False per NoSurprise twin)."""
    out = copy.deepcopy(cfg_on)
    out["referee"]["use_surprise_plasticity"] = False
    out["referee"]["use_chapter_tags"] = False
    validate_config(out)
    return out


def select_surprise_on_pair(screen: list[dict[str, Any]]) -> tuple[int, int, dict[str, Any]]:
    """Bracket selection on Stage 2 stationary Surprise % (seed 101 screen, pre-declared).

    screen items: {'grid_index': int, 'surprise_time_pct': float}.
    Returns two DISTINCT grid indices (cfg_low, cfg_high) and explanation trace.
    """
    ordered = sorted(screen, key=lambda r: (r["surprise_time_pct"], r["grid_index"]))
    eligible = [r for r in ordered if float(r["surprise_time_pct"]) < 2.0]
    chosen: list[dict[str, Any]] = []
    rule_path = ""
    if len(eligible) >= 2:
        # deterministic tie-break for cfg_low: lowest pct, then smallest grid_index
        cfg_low = sorted(eligible, key=lambda r: (float(r["surprise_time_pct"]), int(r["grid_index"])))[0]
        cfg_high_pool = [r for r in eligible if int(r["grid_index"]) != int(cfg_low["grid_index"])]
        cfg_high = sorted(cfg_high_pool, key=lambda r: (-float(r["surprise_time_pct"]), int(r["grid_index"])))[0]
        chosen = [cfg_low, cfg_high]
        rule_path = "two_eligible_bracket_min_and_max_below_2pct"
    else:
        # Fewer than 2 eligible: take all eligible, then fill closest to 1.0% midpoint among remaining.
        chosen = list(eligible)
        chosen_ids = {int(r["grid_index"]) for r in chosen}
        rest = [r for r in ordered if int(r["grid_index"]) not in chosen_ids]
        rest = sorted(rest, key=lambda r: (abs(float(r["surprise_time_pct"]) - 1.0), int(r["grid_index"])))
        for r in rest:
            if len(chosen) >= 2:
                break
            chosen.append(r)
        rule_path = f"fill_to_two_by_closeness_to_1pct_from_{len(eligible)}_eligible"
        if int(chosen[0]["grid_index"]) == int(chosen[1]["grid_index"]):
            raise AssertionError("Duplicate selected configs")

    # Order final pair by surprise_time_pct ascending (deterministic slots 0 and 1).
    chosen_sorted = sorted(chosen, key=lambda r: (float(r["surprise_time_pct"]), int(r["grid_index"])))
    i0, i1 = int(chosen_sorted[0]["grid_index"]), int(chosen_sorted[1]["grid_index"])
    if i0 == i1:
        raise AssertionError("Selection produced identical grid indices")
    return i0, i1, {
        "rule_path": rule_path,
        "n_eligible_below_2pct": len(eligible),
        "selected_grid_indices": [i0, i1],
        "screen_ordered": ordered,
    }


def select_frozen_candidate(
    candidates_meta: list[dict[str, Any]],
) -> dict[str, Any]:
    """Final pre-declared selection from Stage 3 paired results.

    Each item in candidates_meta: {
      'grid_index': int, 'stage2_surprise_pct': float,
      'paired_seeds': list[int], 'paired_deltas': list[float] (b_gain_ON - b_gain_OFF),
      'mean_paired_delta': float or None
    }
    Supported iff stage2_surprise_pct < 2.0 AND mean_paired_delta is not None AND > 0.
    """
    supported = [
        c for c in candidates_meta
        if float(c["stage2_surprise_pct"]) < 2.0
        and c.get("mean_paired_delta") is not None
        and float(c["mean_paired_delta"]) > 0.0
    ]
    if supported:
        best = sorted(
            supported,
            key=lambda c: (-float(c["mean_paired_delta"]), float(c["stage2_surprise_pct"]), int(c["grid_index"])),
        )[0]
        return {
            "chosen_grid_index": int(best["grid_index"]),
            "h2_validation_status": "SUPPORTED_ON_VALIDATION",
            "supported_candidates": [int(c["grid_index"]) for c in supported],
        }
    fallback = sorted(
        candidates_meta,
        key=lambda c: (
            float(c["stage2_surprise_pct"]),
            -(float(c["mean_paired_delta"]) if c.get("mean_paired_delta") is not None else -1e18),
            int(c["grid_index"]),
        ),
    )[0]
    return {
        "chosen_grid_index": int(fallback["grid_index"]),
        "h2_validation_status": "NOT_SUPPORTED_ON_VALIDATION",
        "supported_candidates": [],
    }


def quantile_stats(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    qs = np.percentile(arr, [50, 90, 95, 99, 99.5]).tolist()
    return {
        "mean": float(arr.mean()), "std": float(arr.std()),
        "p50": float(qs[0]), "p90": float(qs[1]), "p95": float(qs[2]),
        "p99": float(qs[3]), "p99_5": float(qs[4]), "max": float(arr.max()),
    }


def greedy_eval_perm(agent: GAR1, perm: list[int], eval_envs: list, env_cfg: dict,
                     episodes: int = 3, max_raw_frames: int = 20000, label: str = "") -> list[dict[str, Any]]:
    """Greedy eval on separate persistent workers with explicit scorer-side permutation."""
    snap = agent.snapshot_for_eval()
    snap.eval_mode(True)
    rows = []
    try:
        for ep_idx in range(episodes):
            while len(eval_envs) <= ep_idx:
                ev = WorkerClient("pong", config=env_cfg, timeout=120.0)
                eval_envs.append(ev)
            ev = eval_envs[ep_idx]
            perm_id = ev.set_perm(perm)
            r = ev.reset(seed=7000 + ep_idx)
            obs = r["agent"]["rgb"]
            ret = 0.0
            raw = 0
            dec = 0
            ended_reason = "max_raw_frames"
            term_b = trunc_b = False
            while raw < max_raw_frames:
                a = snap.act(obs)
                st = ev.step(a)
                ap, sc = st["agent"], st["scorer"]
                rb, tb, trb = float(ap["reward"]), bool(ap["terminated"]), bool(ap["truncated"])
                snap.observe(rb, ap["rgb"], tb, trb)
                ret += rb
                raw += int(sc.get("raw_frames_advanced", 4))
                dec += 1
                obs = ap["rgb"]
                term_b, trunc_b = tb, trb
                if tb or trb:
                    ended_reason = "terminated" if tb else "truncated"
                    break
            snap.end_episode()
            rows.append({
                "label": label, "eval_ep_idx": ep_idx, "eval_seed": 7000 + ep_idx,
                "perm": list(perm), "perm_id": int(perm_id),
                "greedy_return": float(ret), "eval_raw_frames": int(raw),
                "eval_decision_steps": int(dec), "terminated": bool(term_b),
                "truncated": bool(trunc_b), "ended_reason": ended_reason,
            })
    finally:
        del snap
        gc.collect()
    return rows


def run_live_stream(cfg: dict, seed: int, schedule: str, max_post_warm_decisions: int,
                    device: str, env_cfg: dict, warm: list, out_dir: Path,
                    run_tag: str, live_time_budget_s: float,
                    do_stage3_evals: bool = False, eval_envs: list | None = None) -> dict[str, Any]:
    """One live Pong stream on a validation seed after run_shared_warmup."""
    assert_validation_seeds([seed])
    set_global_seeds(seed)
    client = WorkerClient("pong", config=env_cfg, timeout=120.0)
    t_start_wall = time.perf_counter()
    t_warm = 0.0
    rows_eval: list[dict[str, Any]] = []
    try:
        agent = GAR1(cfg, action_dim=int(client.metadata["action_dim"]), device=device, seed=seed)
        t_w0 = time.perf_counter()
        agent.run_shared_warmup(warm)
        t_warm = time.perf_counter() - t_w0
        lens_hash_freeze = str(agent.frozen_lens_hash)

        vs = ValidationABASchedule(seed) if schedule == "val_aba" else None
        t1 = vs.t1 if vs is not None else None
        cur_perm = list(PERM_A)
        client.set_perm(cur_perm)
        r = client.reset(seed=seed + 500000)
        obs = r["agent"]["rgb"]

        s_t_l, s_fast_l, d1_l, lev_l, mode_l = [], [], [], [], []
        s_fast_win_t1: list[dict[str, Any]] = []
        ep_returns: list[float] = []
        ep_lengths: list[int] = []
        cur_ep_ret = 0.0
        cur_ep_len = 0
        post_switch_step_rewards: list[float] = []
        raw_frames_live = 0
        surprise_steps = 0
        surprise_openings = 0
        chapters = 0
        tidy_count = 0
        tidy_ms_total = 0.0
        pre_eval_done = False
        truncated_by_time = False
        max_mem_size = 0

        t_live0 = time.perf_counter()
        steps_done = 0
        while steps_done < max_post_warm_decisions:
            if (time.perf_counter() - t_live0) > live_time_budget_s:
                truncated_by_time = True
                break
            total_dec = int(agent.decision_count)
            if do_stage3_evals and vs is not None and not pre_eval_done and total_dec >= t1:
                assert eval_envs is not None
                rows_eval.extend(greedy_eval_perm(agent, PERM_A, eval_envs, env_cfg, 3, 20000, "pre_on_permA"))
                rows_eval.extend(greedy_eval_perm(agent, PERM_B, eval_envs, env_cfg, 3, 20000, "pre_on_permB"))
                pre_eval_done = True

            if vs is not None:
                perm, _pid = vs.perm_at(total_dec, agent.action_dim)
            else:
                perm, _pid = list(PERM_A), 0
            if perm != cur_perm:
                client.set_perm(perm)
                cur_perm = list(perm)

            a = int(agent.act(obs))
            st = client.step(a)
            ap, sc = st["agent"], st["scorer"]
            rb = float(ap["reward"])
            tb, trb = bool(ap["terminated"]), bool(ap["truncated"])
            agent.observe(rb, ap["rgb"], tb, trb)
            tel = agent.last_telemetry

            s_t_l.append(float(tel["s_t"]))
            s_fast_l.append(float(tel["s_fast"]))
            d1_l.append(float(tel["d1"]))
            lev_l.append(float(tel["lev"]))
            mode_l.append(int(tel["mode"]))
            if int(tel["mode"]) == 1:
                surprise_steps += 1
            if tel["surprise_opened"]:
                surprise_openings += 1
            if tel["chapter_opened"]:
                chapters += 1
            if tel["trigger_tidy"]:
                tidy_count += 1
                tidy_ms_total += float(tel["tidy_wall_ms"])
            max_mem_size = max(max_mem_size, int(tel["memory_size"]))

            if vs is not None and t1 is not None and abs(total_dec - t1) <= 500:
                s_fast_win_t1.append({
                    "rel_dec": int(total_dec - t1), "s_fast": float(tel["s_fast"]),
                    "s_t": float(tel["s_t"]), "mode": int(tel["mode"]),
                })
            if vs is not None and t1 is not None and total_dec >= t1:
                post_switch_step_rewards.append(rb)

            cur_ep_ret += rb
            cur_ep_len += 1
            raw_frames_live += int(sc.get("raw_frames_advanced", 4))
            steps_done += 1
            if tb or trb:
                ep_returns.append(float(cur_ep_ret))
                ep_lengths.append(int(cur_ep_len))
                cur_ep_ret = 0.0
                cur_ep_len = 0
                agent.end_episode()
                r = client.reset(seed=seed + 500000 + steps_done)
                obs = r["agent"]["rgb"]
            else:
                obs = ap["rgb"]

        live_s = time.perf_counter() - t_live0
        if steps_done and (cur_ep_len > 0):
            pass

        if do_stage3_evals:
            assert eval_envs is not None
            # Restore identity perm on training worker not needed since worker closes now.
            rows_eval.extend(greedy_eval_perm(agent, PERM_B, eval_envs, env_cfg, 3, 20000, "post_on_permB"))
            rows_eval.extend(greedy_eval_perm(agent, PERM_A, eval_envs, env_cfg, 3, 20000, "post_on_permA"))

        def mean_ret(labels: list[str]) -> float | None:
            vals = [r["greedy_return"] for r in rows_eval if r["label"] in labels]
            return float(np.mean(vals)) if vals else None

        npz_path = out_dir / f"{run_tag}_seed{seed}_series.npz"
        np.savez_compressed(
            npz_path,
            s_t=np.asarray(s_t_l, dtype=np.float32),
            s_fast=np.asarray(s_fast_l, dtype=np.float32),
            d1=np.asarray(d1_l, dtype=np.float32),
            lev=np.asarray(lev_l, dtype=np.float32),
            mode=np.asarray(mode_l, dtype=np.int8),
        )
        lens_hash_end = str(agent.frozen_lens_hash)
        result = {
            "run_tag": run_tag, "seed": int(seed), "schedule": schedule,
            "steps_done": int(steps_done),
            "target_post_warm_decisions": int(max_post_warm_decisions),
            "raw_frames_live": int(raw_frames_live),
            "truncated_by_time_budget": bool(truncated_by_time),
            "warmup_replay_s": float(t_warm),
            "live_wall_s": float(live_s),
            "live_dec_per_s": float(steps_done / live_s) if live_s > 0 else 0.0,
            "total_wall_s_excl_startup": float(time.perf_counter() - t_start_wall),
            "lens_hash_freeze": lens_hash_freeze,
            "lens_hash_end": lens_hash_end,
            "lens_unchanged_since_freeze": lens_hash_freeze == lens_hash_end,
            "surprise_time_pct": float(surprise_steps / max(steps_done, 1) * 100.0),
            "surprise_steps": int(surprise_steps),
            "surprise_openings": int(surprise_openings),
            "chapters": int(chapters),
            "tidy_count": int(tidy_count),
            "tidy_ms_total": float(tidy_ms_total),
            "max_memory_size": int(max_mem_size),
            "train_episode_returns": ep_returns,
            "train_episode_lengths": ep_lengths,
            "mean_train_episode_return": float(np.mean(ep_returns)) if ep_returns else None,
            "s_t": quantile_stats(s_t_l),
            "s_fast": quantile_stats(s_fast_l),
            "d1": quantile_stats(d1_l),
            "lev": quantile_stats(lev_l),
            "s_fast_window_t1": s_fast_win_t1,
            "post_switch_train_mean_step_reward": (
                float(np.mean(post_switch_step_rewards)) if post_switch_step_rewards else None
            ),
            "eval_rows": rows_eval,
            "greedy_pre_permA_mean": mean_ret(["pre_on_permA"]),
            "greedy_pre_permB_mean": mean_ret(["pre_on_permB"]),
            "greedy_post_permB_mean": mean_ret(["post_on_permB"]),
            "greedy_post_permA_mean": mean_ret(["post_on_permA"]),
            "series_npz": str(npz_path.relative_to(REPO_ROOT)),
        }
        return result
    finally:
        client.close()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    p.add_argument("--hard-cap-min", type=float, default=56.0)
    p.add_argument("--out-yaml", default=str(REPO_ROOT / "configs" / "gar1_v1_frozen.yaml"))
    args = p.parse_args()

    out_dir = REPO_ROOT / "results" / "phase_b_calibration"
    runs_dir = out_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "run_log.jsonl"
    log_f = open(log_path, "a", encoding="utf-8", buffering=1)

    def log_event(obj: dict[str, Any]) -> None:
        obj = dict(obj)
        obj["elapsed_s"] = round(time.perf_counter() - t_start, 2)
        log_f.write(json.dumps(obj) + "\n")

    t_start = time.perf_counter()
    hard_cap_s = float(args.hard_cap_min) * 60.0
    assert_validation_seeds(VALIDATION_SEEDS)
    pre_decl_path = REPO_ROOT / "docs" / "experiments" / "phase-b" / "pre_declaration.md"
    if not pre_decl_path.exists():
        raise RuntimeError("Pre-declaration file missing; must exist and be committed before Phase B runs")
    pre_decl_sha = sha256_file(pre_decl_path)
    default_cfg_path = REPO_ROOT / "configs" / "gar1_default.yaml"
    default_cfg_sha = sha256_file(default_cfg_path)
    base_cfg = default_config()
    env_cfg = dict(base_cfg["env"])
    env_cfg["frame_skip"] = 4

    (out_dir / "phase_b_run_meta_start.json").write_text(json.dumps({
        "start_wall_clock_epoch": time.time(),
        "git_commit_at_start": git_commit(),
        "git_dirty_at_start": git_dirty(),
        "calibrate_py_sha256": sha256_file(__file__),
        "pre_declaration_sha256": pre_decl_sha,
        "default_config_sha256": default_cfg_sha,
        "hard_cap_min": float(args.hard_cap_min),
        "validation_seeds": list(VALIDATION_SEEDS),
    }, indent=2))

    # Generate / cache shared warm-up files for validation seeds first (scorer-side).
    warm_by_seed: dict[int, list] = {}
    warm_sha_by_seed: dict[int, str] = {}
    for seed in VALIDATION_SEEDS:
        warm, wsha, _, _ = load_or_generate_shared_warmup("pong", env_cfg, seed, REPO_ROOT / "results")
        warm_by_seed[int(seed)] = warm
        warm_sha_by_seed[int(seed)] = str(wsha)
        log_event({"event": "warmup_ready", "seed": int(seed), "sha256": str(wsha)})

    def run_or_load(run_tag: str, seed: int, cfg: dict, schedule: str, n_steps: int,
                    live_budget_s: float, do_stage3: bool = False, extra_meta: dict | None = None) -> dict:
        rpath = runs_dir / f"{run_tag}_seed{seed}.json"
        if rpath.exists():
            saved = json.loads(rpath.read_text())
            if saved.get("config_sha256_json") == _cfg_hash(cfg):
                log_event({"event": "reused_existing_run_json", "tag": run_tag, "seed": seed})
                saved["reused_from_disk"] = True
                return saved
        eval_envs: list = []
        log_event({"event": "run_start", "tag": run_tag, "seed": seed, "schedule": schedule, "target_steps": n_steps})
        try:
            res = run_live_stream(
                cfg, seed, schedule, n_steps, args.device, env_cfg, warm_by_seed[seed], out_dir,
                run_tag, live_budget_s, do_stage3_evals=do_stage3, eval_envs=eval_envs,
            )
        finally:
            for ev in eval_envs:
                ev.close()
            gc.collect()
        res["config"] = cfg
        res["config_sha256_json"] = _cfg_hash(cfg)
        res["warmup_sha256"] = warm_sha_by_seed[seed]
        if extra_meta:
            res.update(extra_meta)
        rpath.write_text(json.dumps(res, indent=2))
        log_event({
            "event": "run_done", "tag": run_tag, "seed": seed, "steps": res["steps_done"],
            "surprise_pct": round(res["surprise_time_pct"], 3), "dec_s": round(res["live_dec_per_s"], 2),
            "truncated_by_time": res["truncated_by_time_budget"],
            "greedy_post_permB": res["greedy_post_permB_mean"],
        })
        return res

    # ---------------- Stage 1: stationary distributions (default config) ----------------
    stage1: dict[int, dict] = {}
    for seed in VALIDATION_SEEDS:
        stage1[seed] = run_or_load("stage1_stationary_default", seed, base_cfg, "stationary", 15000, 230.0)

    sfast_p99 = float(np.median([stage1[s]["s_fast"]["p99"] for s in VALIDATION_SEEDS]))
    sfast_p995 = float(np.median([stage1[s]["s_fast"]["p99_5"] for s in VALIDATION_SEEDS]))
    d1_p50 = float(np.median([stage1[s]["d1"]["p50"] for s in VALIDATION_SEEDS]))
    grid = build_candidate_grid(sfast_p99, sfast_p995, d1_p50)
    grid_record = {
        "formula_inputs": {"s_fast_p99_median": sfast_p99, "s_fast_p99_5_median": sfast_p995, "d1_p50_median": d1_p50},
        "grid": grid,
    }
    (out_dir / "pre_declared_grid.json").write_text(json.dumps(grid_record, indent=2))
    log_event({"event": "grid_built", "formula_inputs": grid_record["formula_inputs"], "grid": grid})

    # ---------------- Stage 2: stationary pre-screen on validation seed 101 ----------------
    screen: list[dict[str, Any]] = []
    stage2_runs: dict[int, dict] = {}
    for idx, cand in enumerate(grid):
        if (time.perf_counter() - t_start) > hard_cap_s * 0.62:
            log_event({"event": "stage2_stopped_by_budget_share", "next_grid_index": idx})
            break
        cfg_c = apply_candidate(base_cfg, cand)
        r = run_or_load(f"stage2_grid{idx}", 101, cfg_c, "stationary", 4000, 85.0)
        stage2_runs[idx] = r
        screen.append({"grid_index": idx, "surprise_time_pct": float(r["surprise_time_pct"]),
                       "surprise_openings": int(r["surprise_openings"]), "steps_done": int(r["steps_done"])})
        (out_dir / "stage2_screen.json").write_text(json.dumps(screen, indent=2))

    if len(screen) < len(grid):
        raise RuntimeError(
            f"Stage 2 stopped early with only {len(screen)}/{len(grid)} cells; "
            "cannot run pre-declared selection on partial grid (report incomplete)"
        )

    idx_low, idx_high, sel_trace = select_surprise_on_pair(screen)
    selected_grid_indices = [int(idx_low), int(idx_high)]
    (out_dir / "stage2_selection_trace.json").write_text(json.dumps(sel_trace, indent=2))
    log_event({"event": "stage2_selected", "selected_grid_indices": selected_grid_indices, "rule": sel_trace["rule_path"]})

    # ---------------- Stage 3: A -> B recovery vs paired NoSurprise twins ----------------
    # Pre-declared launch order: complete (ON, OFF) pairs before starting new ones.
    stage3_runs: dict[tuple[int, int, str], dict] = {}
    pending_cells: list[dict[str, Any]] = []
    plan_cells: list[tuple[int, int, str]] = []
    for seed in VALIDATION_SEEDS:
        for slot, gidx in enumerate(selected_grid_indices):
            for polarity in ("on", "off"):
                plan_cells.append((int(seed), int(slot), polarity))

    for seed, slot, polarity in plan_cells:
        if (time.perf_counter() - t_start) > hard_cap_s * 0.94:
            pending_cells.append({"seed": seed, "slot": slot, "polarity": polarity,
                                  "reason": "hard_cap_budget_share_exceeded"})
            continue
        gidx = selected_grid_indices[slot]
        cand = grid[gidx]
        cfg_on = apply_candidate(base_cfg, cand)
        cfg_run = cfg_on if polarity == "on" else make_no_surprise_twin(cfg_on)
        vs = ValidationABASchedule(seed)
        target_post_warm = int((vs.t1 - 2000) + 5000)  # 5,000 live decisions after Switch 1
        tag = f"stage3_slot{slot}_{polarity}_grid{gidx}"
        r = run_or_load(
            tag, seed, cfg_run, "val_aba", target_post_warm, 185.0,
            do_stage3=True, extra_meta={"slot": slot, "polarity": polarity, "grid_index": gidx, "t1": vs.t1},
        )
        stage3_runs[(seed, slot, polarity)] = r

    # Aggregate paired comparisons over seeds where BOTH ON and OFF completed full target post-switch budget.
    candidates_meta: list[dict[str, Any]] = []
    pair_details: list[dict[str, Any]] = []
    for slot, gidx in enumerate(selected_grid_indices):
        deltas = []
        paired_seeds = []
        for seed in VALIDATION_SEEDS:
            r_on = stage3_runs.get((seed, slot, "on"))
            r_off = stage3_runs.get((seed, slot, "off"))
            both_complete = (
                r_on is not None and r_off is not None
                and not r_on["truncated_by_time_budget"] and not r_off["truncated_by_time_budget"]
                and r_on["steps_done"] == r_off["steps_done"]
            )
            detail = {"grid_index": int(gidx), "slot": slot, "seed": seed, "complete_pair": bool(both_complete)}
            if r_on is not None and r_off is not None:
                pre_b_on = r_on["greedy_pre_permB_mean"]
                post_b_on = r_on["greedy_post_permB_mean"]
                pre_b_off = r_off["greedy_pre_permB_mean"]
                post_b_off = r_off["greedy_post_permB_mean"]
                detail.update({
                    "pre_permA_on": r_on["greedy_pre_permA_mean"], "pre_permB_on": pre_b_on,
                    "post_permB_on": post_b_on, "post_permA_on": r_on["greedy_post_permA_mean"],
                    "pre_permA_off": r_off["greedy_pre_permA_mean"], "pre_permB_off": pre_b_off,
                    "post_permB_off": post_b_off, "post_permA_off": r_off["greedy_post_permA_mean"],
                    "b_gain_on": (post_b_on - pre_b_on) if (post_b_on is not None and pre_b_on is not None) else None,
                    "b_gain_off": (post_b_off - pre_b_off) if (post_b_off is not None and pre_b_off is not None) else None,
                    "post_step_reward_on": r_on["post_switch_train_mean_step_reward"],
                    "post_step_reward_off": r_off["post_switch_train_mean_step_reward"],
                })
                if both_complete and detail["b_gain_on"] is not None and detail["b_gain_off"] is not None:
                    detail["paired_b_gain_delta"] = float(detail["b_gain_on"] - detail["b_gain_off"])
                    deltas.append(float(detail["paired_b_gain_delta"]))
                    paired_seeds.append(int(seed))
                else:
                    detail["paired_b_gain_delta"] = None
            pair_details.append(detail)
        candidates_meta.append({
            "grid_index": int(gidx), "slot": int(slot), "cand": grid[gidx],
            "stage2_surprise_pct": float(stage2_runs[int(gidx)]["surprise_time_pct"]),
            "paired_seeds": paired_seeds,
            "n_paired_seeds": len(paired_seeds),
            "paired_deltas": deltas,
            "mean_paired_delta": float(np.mean(deltas)) if deltas else None,
        })

    sel_final = select_frozen_candidate(candidates_meta)
    chosen_gidx = int(sel_final["chosen_grid_index"])
    frozen_cfg = apply_candidate(base_cfg, grid[chosen_gidx])
    validate_config(frozen_cfg)
    write_yaml(args.out_yaml, frozen_cfg)
    reloaded = load_config(args.out_yaml)  # strict loader verification
    assert reloaded == frozen_cfg, "Frozen YAML did not round-trip through strict load_config"
    frozen_sha = sha256_file(args.out_yaml)

    elapsed_s = time.perf_counter() - t_start
    summary = {
        "validation_seeds_only": list(VALIDATION_SEEDS),
        "elapsed_min": elapsed_s / 60.0,
        "hard_cap_min": float(args.hard_cap_min),
        "git_commit_at_start": git_commit(),
        "calibrate_py_sha256": sha256_file(__file__),
        "pre_declaration_sha256": pre_decl_sha,
        "default_config_sha256": default_cfg_sha,
        "warmup_sha256_by_seed": warm_sha_by_seed,
        "formula_inputs": grid_record["formula_inputs"],
        "grid": grid,
        "stage1_stationary": {str(s): {k: v for k, v in stage1[s].items() if k != "config"} for s in VALIDATION_SEEDS},
        "stage2_screen": screen,
        "stage2_selection_trace": sel_trace,
        "selected_grid_indices": selected_grid_indices,
        "candidates_meta": candidates_meta,
        "stage3_pair_details": pair_details,
        "pending_cells": pending_cells,
        "final_selection": sel_final,
        "frozen_config_path": str(Path(args.out_yaml).resolve().relative_to(REPO_ROOT)),
        "frozen_sha256": frozen_sha,
    }
    (out_dir / "calibration_summary.json").write_text(json.dumps(summary, indent=2))
    log_event({"event": "phase_b_done", "frozen_sha256": frozen_sha, "final_selection": sel_final,
               "elapsed_min": round(elapsed_s / 60.0, 2), "pending_cells": len(pending_cells)})
    log_f.close()
    print(json.dumps({
        "elapsed_min": round(elapsed_s / 60.0, 2), "frozen_sha256": frozen_sha,
        "final_selection": sel_final, "pending_cells": pending_cells,
    }, indent=2))
    return 0


def _cfg_hash(cfg: dict) -> str:
    import hashlib
    blob = json.dumps(cfg, sort_keys=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
