"""Diagnostic probes for Pong core learning and Surprise non-activation (validation seeds ONLY).

Runs ONLY on validation seeds (101, 102). Never touches test seeds [0..4] or edits gar/core.
ProbeGAR1 is a read-only subclass of GAR1: all instrumentation happens BEFORE super().observe(),
uses only pure feature/prediction reads, and asserts:
  1) computed pre-update e_sq matches GAR1's own tel['e_sq'] (proving identical z_next math), and
  2) in tests, bit-identical W / Q / referee state vs plain GAR1 under identical observations.
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch

from gar.core.agent import GAR1
from gar.core.config import REPO_ROOT, default_config, load_config
from environments.worker_client import WorkerClient
from experiments.calibrate import (
    PERM_A,
    PERM_B,
    ValidationABASchedule,
    apply_candidate,
    assert_validation_seeds,
)
from experiments.run_train import load_or_generate_shared_warmup
from experiments.utils import sha256_file, write_yaml, set_global_seeds


class ProbeGAR1(GAR1):
    """GAR1 with non-invasive pre-update probes. Overrides nothing mathematical."""

    def __init__(self, cfg: dict, action_dim: int, device: str = "cuda", seed: int = 0,
                 max_steps: int = 20000, t1_step: int | None = None):
        super().__init__(cfg, action_dim, device=device, seed=seed)
        self._probe_max = int(max_steps)
        self._probe_t1 = t1_step  # total decision count at which W is frozen for counterfactual probe
        self._w_frozen_t1: torch.Tensor | None = None
        self._cols = [
            "a_t", "beta", "d1", "s_t", "s_fast", "mode", "conf_mem", "conf_rb", "was_confident_raw",
            "consec_high_conf", "e_sq_online", "e_sq_static", "e_sq_motion", "e_sq_frozenW",
            "esq_a0", "esq_a1", "esq_a2", "esq_a3", "q_rb_spread", "q_mem_spread", "q_blend_spread",
            "covered_cnt", "noise2_post", "referee_lev_ema", "r_t",
        ]
        self._arr = np.zeros((self._probe_max, len(self._cols)), dtype=np.float64)
        self._n = 0

    @torch.no_grad()
    def observe(self, reward: float, next_obs_rgb_uint8, terminated: bool, truncated: bool) -> None:
        p = self.pending
        if p is None or p.get("warmup", False) or self._eval_mode:
            super().observe(reward, next_obs_rgb_uint8, terminated, truncated)
            return

        total_dec = int(self.decision_count)
        if self._probe_t1 is not None and total_dec == self._probe_t1 and self._w_frozen_t1 is None:
            self._w_frozen_t1 = self.model.W.detach().clone()

        nx = self._gray_u8_cpu(next_obs_rgb_uint8).to(self.device)
        f_next_pre = self.lens.f_tilde(nx)
        z_next_pre = self.lens.build_z(f_next_pre, p["f_tilde_t"])

        err_vec = z_next_pre - p["z_pred_hat"]
        df = int(self.lens.d_f)
        e_sq_pre_t = (err_vec ** 2).mean()
        e_sq_static_t = (err_vec[:df] ** 2).mean()
        e_sq_motion_t = (err_vec[df:] ** 2).mean()

        if self._w_frozen_t1 is not None and total_dec >= self._probe_t1:
            phi_t = self.model.make_phi(p["z_t"])
            z_hat_fw = (phi_t @ self._w_frozen_t1[int(p["a_t"])])[: self.lens.d_z]
            e_sq_fw_t = ((z_next_pre - z_hat_fw) ** 2).mean()
        else:
            e_sq_fw_t = e_sq_pre_t
        e_sq_pre, e_sq_static, e_sq_motion, e_sq_fw = torch.stack([
            e_sq_pre_t.reshape(()), e_sq_static_t.reshape(()),
            e_sq_motion_t.reshape(()), e_sq_fw_t.reshape(()),
        ]).tolist()

        # All-action counterfactual predictions from CURRENT pre-update W (no learning).
        z_hat_all, _ = self.model.predict_batch(p["z_t"].unsqueeze(0))
        z_hat_all = z_hat_all[0]  # [A, d_z]
        esq_by_a = ((z_next_pre.unsqueeze(0) - z_hat_all) ** 2).mean(dim=1).detach().cpu().tolist()

        # Value spreads every 10 steps (0 on off-steps, flagged by exact 0.0 presence — use -1 sentinel for unsampled).
        if self._n % 10 == 0:
            q_rb = self.model.q_rb_batch(p["z_t"].unsqueeze(0), float(self.cfg["memory"]["gamma"]))[0]
            q_mem, _, _, covered = self.memory.query_batch(
                p["k_t"].unsqueeze(0), int(self.referee.chapter),
                float(self.cfg["policy"]["chapter_bonus"]), bool(self.cfg["referee"]["use_chapter_tags"]),
            )
            qm = q_mem[0]
            cov = covered[0]
            qm_eff = torch.where(cov, qm, q_rb)
            beta_b = float(p["beta0"].item())
            qb = beta_b * qm_eff + (1.0 - beta_b) * q_rb
            qrb_sp = float((q_rb.max() - q_rb.min()).item())
            qm_sp = float((qm_eff.max() - qm_eff.min()).item())
            qb_sp = float((qb.max() - qb.min()).item())
            cov_n = int(cov.sum().item())
        else:
            qrb_sp = qm_sp = qb_sp = cov_n = -1.0

        # Call real GAR1 learning path.
        super().observe(reward, next_obs_rgb_uint8, terminated, truncated)
        tel = self.last_telemetry
        assert abs(float(tel["e_sq"]) - e_sq_pre) < 1e-4, (
            f"Probe z_next mismatch: probe={e_sq_pre} agent={tel['e_sq']}"
        )

        if self._n < self._probe_max:
            cm, cr = float(tel["conf_mem"]), float(tel["conf_rb"])
            was_conf = 1.0 if max(cm, cr) > float(self.cfg["referee"]["conf_thresh"]) else 0.0
            vals = [
                float(p["a_t"]), float(p["beta0"].item()), float(tel["d1"]),
                float(tel["s_t"]), float(tel["s_fast"]), float(tel["mode"]),
                cm, cr, was_conf, float(self.referee.consec_high_conf),
                e_sq_pre, e_sq_static, e_sq_motion, e_sq_fw,
                float(esq_by_a[0]), float(esq_by_a[1]), float(esq_by_a[2]), float(esq_by_a[3]),
                qrb_sp, qm_sp, qb_sp, cov_n,
                float(self.referee.noise2), float(self.referee.ema_lev), float(reward),
            ]
            self._arr[self._n] = vals
            self._n += 1

    def probe_array(self) -> np.ndarray:
        return self._arr[:self._n].copy()


def run_fixed_action_baselines(seeds=(101, 102), n_decisions: int = 3000) -> list[dict]:
    assert_validation_seeds(seeds)
    out = []
    env_cfg = {"name": "pong", "maze_id": "MiniGrid-FourRooms-v0", "mario_env_id": "SuperMarioBros-1-1-v0",
               "frame_skip": 4, "schedule": "stationary", "mario_reward": "env",
               "mario_score_reward_scale": 0.01, "maze_layout_mode": "fixed"}
    for seed in seeds:
        for label in ("NOOP_0", "FIRE_1", "UP_2", "DOWN_3", "RANDOM_UNIFORM"):
            c = WorkerClient("pong", config=env_cfg, timeout=60.0)
            try:
                r = c.reset(seed=int(seed) + 500000)
                rng = np.random.Generator(np.random.PCG64(int(seed) + 777000))
                a_fixed = {"NOOP_0": 0, "FIRE_1": 1, "UP_2": 2, "DOWN_3": 3}.get(label, -1)
                ep_rets, ep_lens = [], []
                cur_r, cur_l = 0.0, 0
                raw_total = 0
                for i in range(n_decisions):
                    a = int(rng.integers(0, 4)) if a_fixed < 0 else a_fixed
                    s = c.step(a)
                    ap, sc = s["agent"], s["scorer"]
                    cur_r += float(ap["reward"])
                    cur_l += 1
                    raw_total += int(sc.get("raw_frames_advanced", 4))
                    if ap["terminated"] or ap["truncated"]:
                        ep_rets.append(cur_r)
                        ep_lens.append(cur_l)
                        cur_r, cur_l = 0.0, 0
                        r = c.reset(seed=int(seed) + 500000 + i)
            finally:
                c.close()
            out.append({
                "seed": int(seed), "policy": label, "decisions": n_decisions, "raw_frames": raw_total,
                "episodes_completed": len(ep_rets),
                "mean_episode_return": float(np.mean(ep_rets)) if ep_rets else None,
                "max_episode_return": float(max(ep_rets)) if ep_rets else None,
                "mean_episode_decisions": float(np.mean(ep_lens)) if ep_lens else None,
                "mean_points_per_decision": float(-np.mean(ep_rets) / np.mean(ep_lens)) if ep_lens and ep_rets else None,
            })
    return out


def summarize_window(arr: np.ndarray, cols: list[str], sl: slice, open_thresh: float) -> dict:
    idx = {c: i for i, c in enumerate(cols)}
    sub = arr[sl]
    a_t = sub[:, idx["a_t"]].astype(int)
    esq = np.stack([sub[:, idx[f"esq_a{k}"]] for k in range(4)], axis=1)
    best_a = np.argmin(esq, axis=1)
    ud_mask = (a_t == 2) | (a_t == 3)
    # Swapped action for UP(2)<->DOWN(3)
    swap_map = np.array([0, 1, 3, 2])
    a_swap = swap_map[a_t]
    esq_self = esq[np.arange(len(a_t)), a_t]
    esq_swap = esq[np.arange(len(a_t)), a_swap]
    log_ratio_ud = np.log((esq_self[ud_mask] + 1e-12) / (esq_swap[ud_mask] + 1e-12))
    sfast = sub[:, idx["s_fast"]]
    above = (sfast > open_thresh).astype(int)
    # Max consecutive run of above-open s_fast
    max_run = cur_run = 0
    for v in above:
        cur_run = cur_run + 1 if v else 0
        max_run = max(max_run, cur_run)
    # Fraction of frames with d1 small / beta spread stats sampled every 10
    sp_mask = sub[:, idx["q_rb_spread"]] >= 0
    out = {
        "n_steps": int(len(sub)),
        "action_hist": {str(k): int((a_t == k).sum()) for k in range(4)},
        "action_frac": {str(k): float((a_t == k).mean()) for k in range(4)},
        "beta_mean": float(sub[:, idx["beta"]].mean()),
        "beta_p10_p50_p90": np.percentile(sub[:, idx["beta"]], [10, 50, 90]).tolist(),
        "s_t_mean_p50_p90": [float(sub[:, idx["s_t"]].mean()), float(np.median(sub[:, idx["s_t"]])), float(np.percentile(sub[:, idx["s_t"]], 90))],
        "s_fast_mean_p50_p90": [float(sfast.mean()), float(np.median(sfast)), float(np.percentile(sfast, 90))],
        "surprise_mode_pct": float((sub[:, idx["mode"]] == 1).mean() * 100.0),
        "frac_sfast_above_open": float((sfast > open_thresh).mean()),
        "frac_sfast_above_open_AND_confident": float(((sfast > open_thresh) & (sub[:, idx["was_confident_raw"]] > 0.5)).mean()),
        "max_consec_steps_sfast_above_open": int(max_run),
        "e_sq_mean_p50": [float(sub[:, idx["e_sq_online"]].mean()), float(np.median(sub[:, idx["e_sq_online"]]))],
        "e_sq_frozenW_mean_p50": [float(sub[:, idx["e_sq_frozenW"]].mean()), float(np.median(sub[:, idx["e_sq_frozenW"]]))],
        "e_sq_static_mean": float(sub[:, idx["e_sq_static"]].mean()),
        "e_sq_motion_mean": float(sub[:, idx["e_sq_motion"]].mean()),
        "motion_share_of_error_energy": float(sub[:, idx["e_sq_motion"]].sum() / max((sub[:, idx["e_sq_static"]] + sub[:, idx["e_sq_motion"]]).sum(), 1e-12)),
        "noise2_post_mean": float(sub[:, idx["noise2_post"]].mean()),
        "action_identifiability_all": float((best_a == a_t).mean()),
        "action_identifiability_ud_only": float((best_a[ud_mask] == a_t[ud_mask]).mean()) if ud_mask.any() else None,
        "log_esq_self_over_esq_swapped_ud_mean": float(log_ratio_ud.mean()) if len(log_ratio_ud) else None,
        "frac_self_better_than_swapped_ud": float((esq_self[ud_mask] < esq_swap[ud_mask]).mean()) if ud_mask.any() else None,
        "n_ud_steps": int(ud_mask.sum()),
        "q_rb_spread_mean_p50": ([float(sub[sp_mask, idx["q_rb_spread"]].mean()), float(np.median(sub[sp_mask, idx["q_rb_spread"]]))] if sp_mask.any() else None),
        "q_mem_spread_mean_p50": ([float(sub[sp_mask, idx["q_mem_spread"]].mean()), float(np.median(sub[sp_mask, idx["q_mem_spread"]]))] if sp_mask.any() else None),
        "q_blend_spread_mean_p50": ([float(sub[sp_mask, idx["q_blend_spread"]].mean()), float(np.median(sub[sp_mask, idx["q_blend_spread"]]))] if sp_mask.any() else None),
        "covered_cnt_mean": float(sub[sp_mask, idx["covered_cnt"]].mean()) if sp_mask.any() else None,
        "train_mean_step_reward": float(sub[:, idx["r_t"]].mean()),
        "train_total_reward_sum": float(sub[:, idx["r_t"]].sum()),
    }
    return out


def select_stream_perm(schedule: str, vs, total_dec: int, action_dim: int) -> list[int]:
    """Pure schedule selector: stationary NEVER swaps regardless of vs object."""
    if schedule == "stationary" or vs is None:
        return list(range(action_dim))
    if schedule != "val_aba":
        raise ValueError(f"Unknown probe schedule: {schedule}")
    perm, _ = vs.perm_at(int(total_dec), action_dim)
    return perm


def run_probe_stream(cfg: dict, seed: int, schedule: str, n_post_warm: int, device: str,
                     warm: list, out_dir: Path, tag: str, live_time_budget_s: float = 600.0) -> dict:
    assert_validation_seeds([seed])
    set_global_seeds(seed)
    env_cfg = dict(cfg["env"])
    env_cfg["frame_skip"] = 4
    ref_t1 = ValidationABASchedule(seed).t1  # reference index for window alignment / W clone only
    vs = ValidationABASchedule(seed) if schedule == "val_aba" else None
    t1 = ref_t1 if vs is not None else None
    client = WorkerClient("pong", config=env_cfg, timeout=120.0)
    eval_envs = []
    try:
        agent = ProbeGAR1(cfg, action_dim=int(client.metadata["action_dim"]), device=device, seed=seed,
                          max_steps=n_post_warm, t1_step=ref_t1)
        agent.run_shared_warmup(warm)
        lens_h0 = str(agent.frozen_lens_hash)
        cur_perm = list(PERM_A)
        pid0 = int(client.set_perm(cur_perm))
        perm_change_log = [{"kind": "init", "post_warm_step": 0, "total_dec": int(agent.decision_count),
                            "perm": list(cur_perm), "perm_id_returned": pid0}]
        r = client.reset(seed=int(seed) + 500000)
        obs = r["agent"]["rgb"]
        t0 = time.perf_counter()
        steps_done = 0
        raw_live = 0
        ep_rets, ep_lens = [], []
        cur_r, cur_l = 0.0, 0
        time_trunc = False
        while steps_done < n_post_warm:
            if (time.perf_counter() - t0) > live_time_budget_s:
                time_trunc = True
                break
            total_dec = int(agent.decision_count)
            perm = select_stream_perm(schedule, vs, total_dec, agent.action_dim)
            if perm != cur_perm:
                pid = int(client.set_perm(perm))
                perm_change_log.append({"kind": "switch", "post_warm_step": int(steps_done),
                                        "total_dec": int(total_dec), "perm": list(perm),
                                        "perm_id_returned": pid})
                cur_perm = list(perm)
            a = int(agent.act(obs))
            st = client.step(a)
            ap, sc = st["agent"], st["scorer"]
            rb, tb, trb = float(ap["reward"]), bool(ap["terminated"]), bool(ap["truncated"])
            agent.observe(rb, ap["rgb"], tb, trb)
            cur_r += rb
            cur_l += 1
            raw_live += int(sc.get("raw_frames_advanced", 4))
            steps_done += 1
            if tb or trb:
                ep_rets.append(float(cur_r))
                ep_lens.append(int(cur_l))
                cur_r, cur_l = 0.0, 0
                agent.end_episode()
                r = client.reset(seed=int(seed) + 500000 + steps_done)
                obs = r["agent"]["rgb"]
            else:
                obs = ap["rgb"]
        live_s = time.perf_counter() - t0

        arr = agent.probe_array()
        np.savez_compressed(out_dir / f"{tag}_seed{seed}.npz", arr=arr, cols=np.array(agent._cols))

        # Greedy eval at end on permA and permB (3 episodes each, cap 20k raw frames).
        from experiments.calibrate import greedy_eval_perm
        eval_rows = []
        eval_rows.extend(greedy_eval_perm(agent, PERM_A, eval_envs, env_cfg, 3, 20000, "end_permA"))
        eval_rows.extend(greedy_eval_perm(agent, PERM_B, eval_envs, env_cfg, 3, 20000, "end_permB"))

        # Runtime permutation integrity assertions (hard fail if schedule misapplied).
        if schedule == "stationary":
            assert all(e["kind"] == "init" for e in perm_change_log), (
                f"Stationary stream applied a switch: {perm_change_log}"
            )
            assert all(e["perm_id_returned"] == 0 for e in perm_change_log), (
                f"Stationary worker reported non-identity perm_id: {perm_change_log}"
            )
        elif schedule == "val_aba":
            sw_entries = [e for e in perm_change_log if e["kind"] == "switch"]
            assert sw_entries and sw_entries[0]["total_dec"] == ref_t1 and sw_entries[0]["perm_id_returned"] == 1, (
                f"A->B stream did not switch at expected t1={ref_t1}: {perm_change_log}"
            )

        # Window slices in post-warm-up step coordinates: switch index = ref_t1 - 2000 on both schedules.
        sw_idx = int(ref_t1 - 2000)
        pre_sl = slice(max(0, sw_idx - 4000), sw_idx)
        post_sl = slice(sw_idx, min(steps_done, sw_idx + 4500))
        open_t = float(cfg["referee"]["open_thresh"])
        summary = {
            "tag": tag, "seed": int(seed), "schedule": schedule, "steps_done": int(steps_done),
            "raw_live_frames": int(raw_live), "live_wall_s": float(live_s),
            "live_dec_s": float(steps_done / live_s) if live_s else 0.0,
            "time_truncated": bool(time_trunc), "t1_total_dec": t1, "ref_t1_total_dec": ref_t1,
            "switch_post_warm_idx": int(sw_idx), "perm_change_log": perm_change_log,
            "lens_hash_unchanged": lens_h0 == str(agent.frozen_lens_hash),
            "surprise_openings_total": int(agent.surprise_openings),
            "mean_train_ep_return": float(np.mean(ep_rets)) if ep_rets else None,
            "mean_train_ep_len": float(np.mean(ep_lens)) if ep_lens else None,
            "n_train_episodes": len(ep_rets),
            "greedy_end_permA_mean": float(np.mean([r["greedy_return"] for r in eval_rows if r["label"] == "end_permA"])),
            "greedy_end_permB_mean": float(np.mean([r["greedy_return"] for r in eval_rows if r["label"] == "end_permB"])),
            "greedy_end_permA_rets": [r["greedy_return"] for r in eval_rows if r["label"] == "end_permA"],
            "greedy_end_permB_rets": [r["greedy_return"] for r in eval_rows if r["label"] == "end_permB"],
            "window_pre_4k": summarize_window(arr, agent._cols, pre_sl, open_t),
            "window_post_4500": summarize_window(arr, agent._cols, post_sl, open_t),
            "open_thresh": open_t, "close_thresh": float(cfg["referee"]["close_thresh"]),
            "tau_close": float(cfg["policy"]["tau_close"]),
        }
        (out_dir / f"{tag}_seed{seed}.json").write_text(json.dumps(summary, indent=2))
        return summary
    finally:
        client.close()
        for ev in eval_envs:
            ev.close()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    out_dir = REPO_ROOT / "results" / "pong_diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    log_f = open(out_dir / "diag_log.jsonl", "a", encoding="utf-8", buffering=1)

    def log(ev: dict):
        ev["elapsed_s"] = round(time.perf_counter() - t_start, 2)
        log_f.write(json.dumps(ev) + "\n")
        print(json.dumps(ev), flush=True)

    seeds = (101, 102)
    assert_validation_seeds(seeds)

    # 1. Fixed-action references (fast env-only probes).
    fa_path = out_dir / "fixed_action_baselines.json"
    if fa_path.exists():
        fixed = json.loads(fa_path.read_text())
    else:
        fixed = run_fixed_action_baselines(seeds, 3000)
        fa_path.write_text(json.dumps(fixed, indent=2))
    log({"event": "fixed_action_done", "n_rows": len(fixed)})

    base_cfg = default_config()
    env_cfg = dict(base_cfg["env"])
    env_cfg["frame_skip"] = 4

    # 2. Matched counterfactual pairs: seed 101 (default cfg stationary vs aba) and
    #    seed 102 (default cfg stationary vs aba) + seed 101 with g3 thresholds (stationary vs aba).
    g3_cfg = apply_candidate(base_cfg, {"open_thresh": 9.51, "close_thresh": 1.4, "tau_close": 0.0302})
    runs_spec = []
    for seed in (101, 102):
        t1 = ValidationABASchedule(seed).t1
        n_steps = (t1 - 2000) + 4500
        runs_spec.extend([
            (f"default_stat_s{seed}", base_cfg, seed, "stationary", n_steps),
            (f"default_aba_s{seed}", base_cfg, seed, "val_aba", n_steps),
        ])
    t1_101 = ValidationABASchedule(101).t1
    n_101 = (t1_101 - 2000) + 4500
    runs_spec.extend([
        ("g3_stat_s101", g3_cfg, 101, "stationary", n_101),
        ("g3_aba_s101", g3_cfg, 101, "val_aba", n_101),
    ])

    warm_cache = {}
    summaries = []
    for tag, cfg, seed, sched, n_steps in runs_spec:
        # Hard 28-minute launch guard for new streams (each stream ~3 min).
        if (time.perf_counter() - t_start) > 29 * 60 - 260:
            log({"event": "skip_remaining_by_hard_cap", "tag": tag})
            continue
        jp = out_dir / f"{tag}_seed{seed}.json"
        if seed not in warm_cache:
            warm, _, _, _ = load_or_generate_shared_warmup("pong", env_cfg, seed, REPO_ROOT / "results")
            warm_cache[seed] = warm
        log({"event": "stream_start", "tag": tag, "target_steps": n_steps})
        if jp.exists():
            s = json.loads(jp.read_text())
            log({"event": "stream_reused", "tag": tag})
        else:
            s = run_probe_stream(cfg, seed, sched, n_steps, args.device, warm_cache[seed], out_dir, tag)
            log({
                "event": "stream_done", "tag": tag, "steps": s["steps_done"],
                "dec_s": round(s["live_dec_s"], 2), "train_ret": s["mean_train_ep_return"],
                "greedy_A": s["greedy_end_permA_mean"], "greedy_B": s["greedy_end_permB_mean"],
            })
        summaries.append(s)

    if len(summaries) != len(runs_spec):
        raise RuntimeError(f"Only {len(summaries)}/{len(runs_spec)} probe streams completed")
    # End-to-end divergence invariant: matched stationary and ABA series that exist in
    # runs_spec MUST be pre-switch identical and post-switch divergent on raw arrays.
    tags_present = {s["tag"] for s in summaries}
    for prefix in ("default", "g3"):
        for seed in (101, 102):
            st_tag, ab_tag = f"{prefix}_stat_s{seed}", f"{prefix}_aba_s{seed}"
            if st_tag not in tags_present or ab_tag not in tags_present:
                continue
            st_m = next(s for s in summaries if s["tag"] == st_tag)
            ab_m = next(s for s in summaries if s["tag"] == ab_tag)
            assert len(st_m["perm_change_log"]) == 1 and st_m["perm_change_log"][0]["perm"] == PERM_A
            assert [x["perm_id_returned"] for x in ab_m["perm_change_log"]] == [0, 1]
            t1_idx = int(ab_m["t1_total_dec"]) - 2000
            zst = np.load(out_dir / f"{st_tag}_seed{seed}.npz")
            zab = np.load(out_dir / f"{ab_tag}_seed{seed}.npz")
            cols = list(zst["cols"])
            S, A = zst["arr"], zab["arr"]
            ai, ei = cols.index("a_t"), cols.index("e_sq_online")
            assert int((S[:t1_idx, ai] != A[:t1_idx, ai]).sum()) == 0, f"Pre-switch diverged: {prefix} s{seed}"
            assert int((S[t1_idx:t1_idx+4500, ei] != A[t1_idx:t1_idx+4500, ei]).sum()) > 1000, (
                f"Post-switch did NOT diverge: {prefix} s{seed}"
            )

    all_out = {
        "elapsed_min": (time.perf_counter() - t_start) / 60.0,
        "seeds_used": list(seeds),
        "fixed_action_baselines": fixed,
        "probe_streams": summaries,
    }
    (out_dir / "diagnostics_summary.json").write_text(json.dumps(all_out, indent=2))
    log({"event": "all_diagnostics_done", "elapsed_min": round(all_out["elapsed_min"], 2), "streams": len(summaries)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
