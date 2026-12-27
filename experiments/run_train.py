"""Single (arm, schedule, seed) training run with shared warm-up, eval, and resume."""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from baselines import CleanKNN_HC, MFEC, Random, RunRightPriorArgmax, RunRightPriorSample
from environments.worker_client import WorkerClient
from gar.core.agent import GAR1
from gar.core.config import REPO_ROOT as CORE_ROOT, load_config
from experiments.utils import CsvWriter, JsonlWriter, git_commit, git_dirty, sha256_file, set_global_seeds, write_yaml

def resolve_env_defaults(cfg: dict[str, Any], env_name: str | None = None, schedule: str | None = None,
                         frame_skip: int | None = None) -> dict[str, Any]:
    out = copy.deepcopy(cfg)
    if env_name is not None:
        out["env"]["name"] = env_name
    name = out["env"]["name"].lower()
    if frame_skip is not None:
        out["env"]["frame_skip"] = int(frame_skip)
    elif name in ("pong", "mario"):
        out["env"]["frame_skip"] = 4
    elif name == "maze":
        out["env"]["frame_skip"] = 1
    else:
        raise ValueError(f"Unknown env.name: {out['env']['name']!r}")
    if schedule is not None:
        out["env"]["schedule"] = schedule
    if out["env"]["schedule"] not in ("stationary", "aba_switch"):
        raise ValueError(f"Unknown schedule: {out['env']['schedule']}")
    return out


SWITCH_PERM_IDENTITY = 0
SWITCH_PERM_B = 1


class SwitchSchedule:
    """Scorer-only hidden permutation schedule; never exposed to agent_payload."""

    def __init__(self, schedule: str, seed: int, game: str):
        self.schedule = schedule
        self.seed = int(seed)
        self.game = game
        self.rng = np.random.Generator(np.random.PCG64(self.seed + 100000))
        self.t1 = None
        self.t2 = None
        if schedule == "aba_switch":
            self.t1 = int(self.rng.integers(15000, 20001))
            self.t2 = self.t1 + int(self.rng.integers(15000, 20001))
        elif schedule != "stationary":
            raise ValueError(f"Unknown schedule: {schedule}")

    def identity_perm(self, action_dim: int) -> list[int]:
        return list(range(action_dim))

    def swap_pair(self, action_dim: int) -> tuple[int, int]:
        if self.game == "pong":
            return (2, 3)  # UP <-> DOWN indices in ['NOOP','FIRE','UP','DOWN']
        if self.game == "maze":
            return (0, 1)  # LEFT <-> RIGHT indices in [left, right, forward]
        if self.game == "mario":
            return (1, 2)  # ['right'] <-> ['right','A']
        raise ValueError(f"Unsupported game for switch schedule: {self.game}")

    def perm_at(self, total_decision_step: int, action_dim: int) -> tuple[list[int], int]:
        perm = list(range(action_dim))
        pid = SWITCH_PERM_IDENTITY
        if self.schedule == "aba_switch" and self.t1 is not None:
            if self.t1 <= total_decision_step < self.t2:
                i, j = self.swap_pair(action_dim)
                perm[i], perm[j] = perm[j], perm[i]
                pid = SWITCH_PERM_B
        return perm, pid


ARM_OVERRIDES: dict[str, dict[str, Any]] = {
    "GAR1": {},
    "GAR1_default": {},
    "GAR1_frozen": {},  # requires --config configs/gar1_v1_frozen.yaml or auto-load if present
    "Pure_RuleBook_RLS": {"policy": {"use_memory": False}},
    "Pure_Scrapbook": {
        "model": {"use_rulebook": False},
        "policy": {"force_beta": 1.0},
        "referee": {"use_surprise_plasticity": False, "use_chapter_tags": False, "use_consolidation": False},
    },
    "no_surprise_no_consol": {
        "referee": {"use_surprise_plasticity": False, "use_chapter_tags": False, "use_consolidation": False},
    },
    "no_surprise_with_consol": {
        "referee": {"use_surprise_plasticity": False, "use_chapter_tags": False, "use_consolidation": True},
    },
    "GAR1_no_consolidation": {"referee": {"use_consolidation": False}},
    "GAR1_fixed_beta": {"policy": {"force_beta": 0.5}},
    "GAR1_no_chapters": {"referee": {"use_chapter_tags": False}},  # default also off; explicit twin control
    "GAR1_chapter_tags_on": {"referee": {"use_chapter_tags": True}},
    "GAR1_planning_on": {"policy": {"use_planning": True}},
    "GAR1_rhythm_on": {"lens": {"use_rhythm_traces": True}},
    "GAR1_cycle_on": {"lens": {"use_cycle_tags": True}},
    "GAR1_ctrl_filters_on": {"lens": {"use_ctrl_filters": True}},
    "GAR1_no_conf_gate": {"referee": {"confidence_gate_in_referee": False}},
    "MFEC": {},
    "CleanKNN_HC": {},
    "Random": {},
    "RunRightPriorSample": {},
    "RunRightPriorArgmax": {},
}

GAR_ARMS = {k for k in ARM_OVERRIDES if k.startswith("GAR1") or k in {
    "Pure_RuleBook_RLS", "Pure_Scrapbook", "no_surprise_no_consol", "no_surprise_with_consol"
}}
FEATURE_BASELINE_ARMS = {"MFEC", "CleanKNN_HC"}


def make_agent(arm: str, cfg: dict[str, Any], action_dim: int, device: str, seed: int):
    if arm in GAR_ARMS:
        return GAR1(cfg, action_dim=action_dim, device=device, seed=seed)
    if arm == "MFEC":
        return MFEC(cfg, action_dim=action_dim, device=device, seed=seed)
    if arm == "CleanKNN_HC":
        return CleanKNN_HC(cfg, action_dim=action_dim, device=device, seed=seed)
    if arm == "Random":
        return Random(cfg, action_dim=action_dim, device=device, seed=seed)
    if arm == "RunRightPriorSample":
        return RunRightPriorSample(cfg, action_dim=action_dim, device=device, seed=seed)
    if arm == "RunRightPriorArgmax":
        return RunRightPriorArgmax(cfg, action_dim=action_dim, device=device, seed=seed)
    raise ValueError(f"Unknown arm: {arm}")


def load_or_generate_shared_warmup(env_name: str, env_cfg: dict[str, Any], seed: int,
                                  results_root: Path, timeout: float = 60.0) -> tuple[list, str, int, Path]:
    warm_dir = results_root / "shared_warmup"
    warm_dir.mkdir(parents=True, exist_ok=True)
    path = warm_dir / f"{env_name}_seed{seed}.npz"
    n_warm = int(env_cfg.get("warmup_steps", 2000))
    if path.exists():
        with np.load(path, allow_pickle=False) as npz:
            # Read each array ONCE from the zip; repeated npz[key] re-decompresses whole arrays.
            rgb_all = npz["rgb"]
            act_all = npz["actions"]
            rew_all = npz["rewards"]
            nxt_all = npz["next_rgb"]
            term_all = npz["terminated"]
            trunc_all = npz["truncated"]
            raw_arr = npz["raw_frames_advanced"] if "raw_frames_advanced" in npz else None
        if len(act_all) >= n_warm:
            records = [
                (rgb_all[i], int(act_all[i]), float(rew_all[i]),
                 nxt_all[i], bool(term_all[i]), bool(trunc_all[i]))
                for i in range(n_warm)
            ]
            raw_warm = int(raw_arr.sum()) if raw_arr is not None else 0
            return records, sha256_file(path), raw_warm, path

    client = WorkerClient(env_name, config=env_cfg, timeout=timeout)
    try:
        action_dim = int(client.metadata["action_dim"])
        r = client.reset(seed=seed + 300000)
        cur = r["agent"]["rgb"].copy()
        rgb0 = np.zeros((n_warm, 64, 64, 3), dtype=np.uint8)
        rgb1 = np.zeros((n_warm, 64, 64, 3), dtype=np.uint8)
        acts = np.zeros(n_warm, dtype=np.int64)
        rews = np.zeros(n_warm, dtype=np.float32)
        terms = np.zeros(n_warm, dtype=bool)
        truncs = np.zeros(n_warm, dtype=bool)
        raws = np.zeros(n_warm, dtype=np.int64)
        rng = np.random.Generator(np.random.PCG64(seed + 300000))
        ep = 0
        for i in range(n_warm):
            a = int(rng.integers(0, action_dim))
            s = client.step(a)
            ap, sc = s["agent"], s["scorer"]
            rgb0[i] = cur
            rgb1[i] = ap["rgb"]
            acts[i] = a
            rews[i] = float(ap["reward"])
            terms[i] = bool(ap["terminated"])
            truncs[i] = bool(ap["truncated"])
            raws[i] = int(sc.get("raw_frames_advanced", 1))
            cur = ap["rgb"].copy()
            if ap["terminated"] or ap["truncated"]:
                ep += 1
                rr = client.reset(seed=seed + 300000 + ep)
                cur = rr["agent"]["rgb"].copy()
        np.savez(
            path, rgb=rgb0, actions=acts, rewards=rews, next_rgb=rgb1,
            terminated=terms, truncated=truncs, raw_frames_advanced=raws,
        )
    finally:
        client.close()

    records = [
        (rgb0[i], int(acts[i]), float(rews[i]), rgb1[i], bool(terms[i]), bool(truncs[i]))
        for i in range(n_warm)
    ]
    return records, sha256_file(path), int(raws.sum()), path


def _worker_env_config(cfg: dict[str, Any]) -> dict[str, Any]:
    return {
        "frame_skip": int(cfg["env"]["frame_skip"]),
        "maze_id": cfg["env"]["maze_id"],
        "mario_env_id": cfg["env"]["mario_env_id"],
        "mario_reward": cfg["env"]["mario_reward"],
        "mario_score_reward_scale": float(cfg["env"]["mario_score_reward_scale"]),
        "maze_layout_mode": cfg["env"]["maze_layout_mode"],
        "schedule": cfg["env"]["schedule"],
    }


def _apply_switch_perm(client: WorkerClient, perm: list[int]) -> None:
    client.set_perm(list(perm))


ACTION_NAMES = {
    "pong": {0: "NOOP", 1: "FIRE", 2: "UP", 3: "DOWN"},
    "maze": {0: "LEFT", 1: "RIGHT", 2: "FORWARD"},
}


def _atomic_write_png(path: Path, rgb: np.ndarray) -> None:
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".png.tmp")
    # Pure observed RGB pixels only — labels/overlays are drawn in HTML, never on the pixels.
    Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(tmp, format="PNG")
    os.replace(tmp, path)


def _atomic_write_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj), encoding="utf-8")
    os.replace(tmp, path)


def run_greedy_eval(agent, env_name: str, env_cfg: dict[str, Any], eval_envs: list[WorkerClient | None],
                    eval_episodes: int, budget_target: int, decision_step: int, live_raw_frames: int,
                    max_eval_raw_frames_per_ep: int = 100000,
                    frames_dir: Path | None = None,
                    live_dir: Path | None = None,
                    meta_info: dict[str, Any] | None = None,
                    eval_perm: list[int] | None = None,
                    eval_perm_id: int = 0) -> tuple[list[dict[str, Any]], list[WorkerClient]]:
    rows: list[dict[str, Any]] = []
    last_live_write = 0.0
    # One deep-copied snapshot per checkpoint; short-term traces reset between episodes.
    snap = agent.snapshot_for_eval()
    snap.eval_mode(True)
    for ep_idx in range(eval_episodes):
        while len(eval_envs) <= ep_idx:
            eval_envs.append(None)
        if eval_envs[ep_idx] is None:
            eval_envs[ep_idx] = WorkerClient(env_name, config=env_cfg, timeout=120.0)
        ev = eval_envs[ep_idx]
        if eval_perm is not None:
            ev.set_perm(list(eval_perm))
        eval_seed = 7000 + ep_idx
        r = ev.reset(seed=eval_seed)
        ap = r["agent"]
        obs = ap["rgb"]
        ep_return = 0.0
        ep_raw = 0
        ep_dec = 0
        score_start = float(r["scorer"].get("score", 0.0) or 0.0)
        last_sc = r["scorer"]
        while ep_raw < max_eval_raw_frames_per_ep:
            a = snap.act(obs)
            last_a = int(a)
            s = ev.step(a)
            ap, last_sc = s["agent"], s["scorer"]
            r_step = float(ap["reward"])
            term_b, trunc_b = bool(ap["terminated"]), bool(ap["truncated"])
            snap.observe(r_step, ap["rgb"], term_b, trunc_b)
            ep_return += r_step
            ep_raw += int(last_sc.get("raw_frames_advanced", 1))
            ep_dec += 1
            obs = ap["rgb"]
            now_t = time.perf_counter()
            if live_dir is not None and ((now_t - last_live_write) >= 0.6 or term_b or trunc_b):
                last_live_write = now_t
                _atomic_write_png(live_dir / "eval_frame.png", obs)
                _atomic_write_json(live_dir / "eval_status.json", {
                    "updated_at": now_t, "mode_label": "greedy_eval", "ep_idx": int(ep_idx),
                    "eval_seed": int(eval_seed), "budget_target_raw_frames": int(budget_target),
                    "eval_ep_return_so_far": float(ep_return), "eval_ep_decisions_so_far": int(ep_dec),
                    "eval_ep_raw_frames_so_far": int(ep_raw), "last_action": int(last_a),
                    "completed_episode_returns": [float(x["greedy_return"]) for x in rows],
                    "eval_perm_id": int(eval_perm_id),
                    **(meta_info or {}),
                })
            if term_b or trunc_b:
                break
        snap.end_episode()
        if frames_dir is not None:
            frames_dir.mkdir(parents=True, exist_ok=True)
            from PIL import Image
            Image.fromarray(np.asarray(obs, dtype=np.uint8)).save(
                frames_dir / f"b{budget_target}_ep{ep_idx}_observed.png"
            )
        row = {
            "budget_target_raw_frames": budget_target,
            "budget_raw_frames": int(live_raw_frames),
            "target_raw_frames": budget_target,
            "decision_step": int(decision_step),
            "eval_ep_idx": ep_idx,
            "eval_seed": eval_seed,
            "eval_perm_id": int(eval_perm_id),
            "greedy_return": float(ep_return),
            "eval_raw_frames": ep_raw,
            "eval_decision_steps": ep_dec,
            "terminated": bool(last_sc.get("terminated", False) if "terminated" in last_sc else ap["terminated"]),
            "truncated": bool(ap["truncated"]),
            "scorer_episode_return_raw": float(last_sc.get("episode_return_raw", ep_return)),
        }
        for k_src, k_dst in (
            ("score", "game_score"), ("x_pos", "x_pos"), ("progress_max", "progress_max"),
            ("flag_get", "flag_get"), ("death", "death"), ("goal_reached", "goal_reached"),
        ):
            if k_src in last_sc:
                row[k_dst] = last_sc[k_src]
        rows.append(row)
    return rows, eval_envs


def run_single(
    arm: str,
    env_name: str,
    schedule: str,
    seed: int,
    cfg: dict[str, Any],
    results_root: Path | None = None,
    run_id: str | None = None,
    device: str = "cuda",
    budget_raw_frames: int | None = None,
    budget_decisions: int | None = None,
    eval_episodes: int | None = None,
    resume: str | Path | None = None,
    timeout: float = 60.0,
) -> dict[str, Any]:
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device='cuda' requested but torch.cuda.is_available() is False")
    set_global_seeds(seed)
    results_root = Path(results_root) if results_root else REPO_ROOT / "results"
    results_root.mkdir(parents=True, exist_ok=True)

    resume_dir = Path(resume) if resume else None
    if resume_dir is not None:
        run_dir = resume_dir
        run_dir.mkdir(parents=True, exist_ok=True)
        run_id = run_dir.name
        append_logs = True
    else:
        import datetime
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        base_id = run_id or f"{env_name}_{arm}_{schedule}_s{seed}_{stamp}"
        run_dir = results_root / base_id
        suffix = 0
        while run_dir.exists() and not resume_dir:
            suffix += 1
            run_dir = results_root / f"{base_id}_r{suffix}"
        run_dir.mkdir(parents=True, exist_ok=True)
        run_id = run_dir.name
        append_logs = False

    env_cfg = _worker_env_config(cfg)
    env_cfg["seed"] = seed
    game_name = env_name.lower()
    env_cfg["name"] = game_name

    warm_records, warm_sha, warm_raw_frames, warm_path = load_or_generate_shared_warmup(
        game_name, env_cfg, seed, results_root, timeout=timeout
    )

    env_client = WorkerClient(game_name, config=env_cfg, timeout=timeout)
    eval_envs: list[WorkerClient | None] = []
    writers: list[Any] = []
    git_hash = git_commit()
    frozen_cfg_sha = hashlib_sha_dict(cfg)
    start_wall = time.perf_counter()

    try:
        action_dim = int(env_client.metadata["action_dim"])
        agent = make_agent(arm, cfg, action_dim, device, seed)
        is_gar = isinstance(agent, GAR1)

        ckpt_payload = None
        if resume_dir is not None and (resume_dir / "last.ckpt.pt").exists():
            ckpt_payload = torch.load(resume_dir / "last.ckpt.pt", weights_only=True)
            agent.load_state_dict(ckpt_payload["agent"])
            rs = ckpt_payload.get("runner", {})
        else:
            rs = {}

        live_dir = run_dir / "live"
        if is_gar or arm in FEATURE_BASELINE_ARMS:
            if not rs:
                agent.run_shared_warmup(warm_records)
        else:
            if not rs and hasattr(agent, "run_shared_warmup"):
                agent.run_shared_warmup(warm_records)

        lens_sha_post_warm = agent.lens_sha256() if hasattr(agent, "lens_sha256") else None
        completed_evals = set(int(x) for x in rs.get("completed_evals", []))
        live_raw_frames = int(rs.get("live_raw_frames", 0))
        post_warmup_decisions = int(rs.get("post_warmup_decisions", 0))
        ep_idx = int(rs.get("episode_idx", 0))
        ep_return = float(rs.get("train_episode_return", 0.0))
        ep_decisions = int(rs.get("train_episode_decisions", 0))
        ep_raw = int(rs.get("train_episode_raw", 0))

        schedule_mgr = SwitchSchedule(schedule, seed, game_name)
        sched_cfg = SwitchSchedule(schedule, seed, game_name)  # ground-truth schedule metadata only
        cur_perm, cur_pid = schedule_mgr.perm_at(2000 + post_warmup_decisions, action_dim)
        _apply_switch_perm(env_client, cur_perm)
        if rs:
            agent.end_episode()

        r0 = env_client.reset(seed=seed + 500000 + (0 if not rs else int(agent.decision_count)))
        obs = r0["agent"]["rgb"]

        config_resolved_path = run_dir / "config_resolved.yaml"
        write_yaml(config_resolved_path, cfg)
        meta = {
            "run_id": run_id, "git_commit": git_hash, "git_dirty_at_start": git_dirty(),
            "config_sha256": frozen_cfg_sha, "config_resolved_sha256": sha256_file(config_resolved_path),
            "lens_sha256": lens_sha_post_warm, "lens_sha256_post_warmup": lens_sha_post_warm,
            "shared_warmup_sha256": warm_sha, "shared_warmup_path": str(warm_path),
            "shared_warmup_transitions": 2000, "shared_warmup_raw_frames": warm_raw_frames,
            "warmup_protocol": "2000-transition shared random-policy warm-up replayed before live loop; budgets are POST-WARM-UP live raw frames",
            "seed": seed, "arm": arm, "schedule": schedule, "env": game_name,
            "reward_mode": cfg["env"]["mario_reward"] if game_name == "mario" else "native_env_reward",
            "action_dim": action_dim, "frame_skip": int(cfg["env"]["frame_skip"]),
            "device": device, "switch_1_decision_step": sched_cfg.t1, "switch_2_decision_step": sched_cfg.t2,
            "budget_type": "post_warmup_raw_frames",
            "resume_note": ("Resumed from last.ckpt.pt with agent+RNG+schedule state restored; live emulator reset to a fresh episode at deterministic derived seed (internal emulator state not serialized)." if rs else None),
        }
        (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        eval_fields = [
            "budget_target_raw_frames", "budget_raw_frames", "target_raw_frames", "decision_step",
            "eval_ep_idx", "eval_seed", "eval_perm_id", "greedy_return", "eval_raw_frames", "eval_decision_steps",
            "terminated", "truncated", "scorer_episode_return_raw", "game_score", "x_pos",
            "progress_max", "flag_get", "death", "goal_reached",
        ]
        ep_fields = [
            "episode_idx", "agent_return", "scorer_return_raw", "decisions", "raw_frames",
            "post_warmup_raw_frames", "total_decision_steps", "mean_mode", "surprise_steps",
        ]
        switch_fields = ["total_decision_step", "post_warmup_raw_frames", "perm_id", "perm", "reason"]
        writers = [
            JsonlWriter(run_dir / "metrics_steps.jsonl", append=append_logs),
            CsvWriter(run_dir / "episodes.csv", ep_fields, append=append_logs),
            CsvWriter(run_dir / "eval_checkpoints.csv", eval_fields, append=append_logs),
            CsvWriter(run_dir / "switch_log.csv", switch_fields, append=append_logs),
        ]
        jsonl_w, ep_w, eval_w, switch_w = writers
        switch_w.write({
            "total_decision_step": 2000 + post_warmup_decisions,
            "post_warmup_raw_frames": live_raw_frames, "perm_id": cur_pid,
            "perm": json.dumps(cur_perm), "reason": "initial_or_resume",
        })

        if schedule == "stationary":
            raw_checkpoints = list(cfg["eval"]["maze_checkpoints_steps"] if game_name == "maze"
                                  else cfg["eval"]["checkpoints_raw_frames"])
        else:
            raw_checkpoints = list(cfg["eval"]["maze_checkpoints_steps"] if game_name == "maze"
                                   else cfg["eval"]["checkpoints_raw_frames"])
        if budget_raw_frames is not None:
            raw_checkpoints = [b for b in raw_checkpoints if b <= budget_raw_frames]
            if budget_raw_frames not in raw_checkpoints:
                raw_checkpoints.append(int(budget_raw_frames))
        if budget_decisions is not None and budget_raw_frames is None:
            # Decision-bounded smoke run: evaluate at crossed standard checkpoints (if any)
            # plus one final checkpoint labeled with exact achieved post-warm-up raw frames.
            max_expected_raw = int(budget_decisions * int(cfg["env"]["frame_skip"]))
            raw_checkpoints = [b for b in raw_checkpoints if b <= max_expected_raw]
        raw_checkpoints = sorted(set(int(b) for b in raw_checkpoints))
        n_eval_eps = int(eval_episodes if eval_episodes is not None else cfg["eval"]["eval_episodes"])

        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()

        train_wall_s = 0.0
        eval_wall_s = 0.0
        last_ckpt_step = post_warmup_decisions
        last_tel: dict[str, Any] = {}
        ep_mode_sum = 0
        last_live_write = 0.0
        recent_actions: list[int] = []
        recent_rewards: list[float] = []
        last_a, last_r = -1, 0.0

        def write_live_status() -> None:
            _atomic_write_png(live_dir / "train_frame.png", obs)
            _atomic_write_json(live_dir / "status.json", {
                "updated_at": time.perf_counter(), "mode_label": "training",
                "run_id": run_id, "arm": arm, "schedule": schedule, "seed": seed, "env": game_name,
                "post_warmup_decisions": int(post_warmup_decisions),
                "live_raw_frames": int(live_raw_frames),
                "ep_return_so_far": float(ep_return), "ep_decisions_so_far": int(ep_decisions),
                "ep_raw_frames_so_far": int(ep_raw), "episode_idx": int(ep_idx),
                "last_action": int(last_a), "last_reward": float(last_r),
                "recent_actions": recent_actions[-24:], "recent_rewards_sum": float(sum(recent_rewards[-24:])),
                "completed_evals": sorted(int(x) for x in completed_evals),
                "scorer_perm_id": int(cur_pid),
                "scorer_note": "scorer_perm_id is ground-truth scorer state, never given to agent",
                "s_fast": float(last_tel.get("s_fast", 0.0)), "s_t": float(last_tel.get("s_t", 0.0)),
                "mode": int(last_tel.get("mode", 0)), "beta": float(last_tel.get("beta", 0.0)),
                "open_thresh": float(cfg["referee"]["open_thresh"]),
                "close_thresh": float(cfg["referee"]["close_thresh"]),
            })

        def save_checkpoint(tag: str) -> None:
            runner_state = {
                "live_raw_frames": live_raw_frames,
                "post_warmup_decisions": post_warmup_decisions,
                "episode_idx": ep_idx, "train_episode_return": ep_return,
                "train_episode_decisions": ep_decisions, "train_episode_raw": ep_raw,
                "completed_evals": sorted(completed_evals),
            }
            payload = {"agent": agent.state_dict(), "runner": runner_state}
            if tag != "last":
                path = run_dir / f"ckpt_{tag}.pt"
                tmp = run_dir / f"ckpt_{tag}.pt.tmp"
                torch.save(payload, tmp)
                os.replace(tmp, path)
            last_tmp = run_dir / "last.ckpt.pt.tmp"
            torch.save(payload, last_tmp)
            os.replace(last_tmp, run_dir / "last.ckpt.pt")

        target_decision_limit = budget_decisions
        max_live_raw_cap = max(raw_checkpoints) * 2 + 50000 if raw_checkpoints else (budget_raw_frames or 50000)

        while True:
            if target_decision_limit is not None and post_warmup_decisions >= target_decision_limit:
                break
            if target_decision_limit is None and raw_checkpoints and live_raw_frames >= max(raw_checkpoints):
                break
            if target_decision_limit is None and not raw_checkpoints and live_raw_frames >= (budget_raw_frames or 10000):
                break
            if live_raw_frames >= max_live_raw_cap and target_decision_limit is None:
                break

            total_dec = int(cfg["lens"]["warmup_steps"]) + post_warmup_decisions
            desired_perm, desired_pid = schedule_mgr.perm_at(total_dec, action_dim)
            if desired_perm != cur_perm:
                _apply_switch_perm(env_client, desired_perm)
                cur_perm, cur_pid = desired_perm, desired_pid
                switch_w.write({
                    "total_decision_step": total_dec, "post_warmup_raw_frames": live_raw_frames,
                    "perm_id": cur_pid, "perm": json.dumps(cur_perm), "reason": "ground_truth_switch",
                })

            t_a = time.perf_counter()
            a = agent.act(obs)
            s = env_client.step(a)
            ap, sc = s["agent"], s["scorer"]
            r_step = float(ap["reward"])
            term, trunc = bool(ap["terminated"]), bool(ap["truncated"])
            agent.observe(r_step, ap["rgb"], term, trunc)
            t_b = time.perf_counter()
            train_wall_s += (t_b - t_a)

            post_warmup_decisions += 1
            raw_adv = int(sc.get("raw_frames_advanced", 1))
            live_raw_frames += raw_adv
            ep_return += r_step
            ep_decisions += 1
            ep_raw += raw_adv
            obs = ap["rgb"]
            last_a, last_r = int(a), r_step
            recent_actions.append(int(a))
            recent_rewards.append(float(r_step))
            if len(recent_actions) > 64:
                del recent_actions[:-64]
                del recent_rewards[:-64]
            tel = getattr(agent, "last_telemetry", {}) or {}
            if tel and "mode" in tel:
                last_tel = tel
                ep_mode_sum += int(tel["mode"])

            is_boundary = term or trunc or (post_warmup_decisions % 10 == 0)
            is_event = bool(tel and (tel.get("surprise_opened") or tel.get("chapter_opened") or tel.get("trigger_tidy")))
            if tel and "mode" in tel and (post_warmup_decisions % 10 == 0 or is_event):
                jsonl_w.write({
                    "post_warmup_decisions": post_warmup_decisions,
                    "post_warmup_raw_frames": live_raw_frames,
                    "total_decision_steps": total_dec + 1,
                    "episode_idx": ep_idx,
                    **{k: tel.get(k) for k in (
                        "s_t", "s_fast", "e_sq", "lev", "d1", "conf_mem", "conf_rb", "mode", "chapter",
                        "surprise_opened", "chapter_opened", "exploring_new_flag", "trigger_tidy",
                        "tidy_wall_ms", "tidy_merged", "beta", "lambda_rls", "alpha_mem", "memory_size",
                    )},
                })

            if term or trunc:
                ep_w.write({
                    "episode_idx": ep_idx, "agent_return": ep_return,
                    "scorer_return_raw": float(sc.get("episode_return_raw", ep_return)),
                    "decisions": ep_decisions, "raw_frames": ep_raw,
                    "post_warmup_raw_frames": live_raw_frames, "total_decision_steps": total_dec + 1,
                    "mean_mode": (ep_mode_sum / max(ep_decisions, 1)), "surprise_steps": getattr(agent, "surprise_steps", 0),
                })
                agent.end_episode()
                ep_idx += 1
                ep_return, ep_decisions, ep_raw, ep_mode_sum = 0.0, 0, 0, 0
                rr = env_client.reset(seed=seed + 500000 + ep_idx)
                obs = rr["agent"]["rgb"]

            for b in raw_checkpoints:
                if live_raw_frames >= b and b not in completed_evals:
                    t_e0 = time.perf_counter()
                    write_live_status()
                    cp_eval, cpid_eval = schedule_mgr.perm_at(int(total_dec + 1), action_dim)
                    rows, eval_envs = run_greedy_eval(
                        agent, game_name, env_cfg, eval_envs, n_eval_eps, b,
                        int(total_dec + 1), live_raw_frames, frames_dir=run_dir / "frames",
                        live_dir=live_dir, meta_info={"run_id": run_id, "arm": arm, "schedule": schedule, "seed": seed},
                        eval_perm=(cp_eval if schedule == "aba_switch" else None), eval_perm_id=int(cpid_eval if schedule == "aba_switch" else 0),
                    )
                    for row in rows:
                        eval_w.write(row)
                    completed_evals.add(b)
                    eval_wall_s += time.perf_counter() - t_e0
                    save_checkpoint(str(b))
                    write_live_status()

            now_t = time.perf_counter()
            if now_t - last_live_write >= 1.0:
                last_live_write = now_t
                write_live_status()

            if post_warmup_decisions - last_ckpt_step >= 2500:
                # Periodic resume checkpoint: write last.ckpt.pt once (not duplicate ckpt_last.pt).
                runner_state = {
                    "live_raw_frames": live_raw_frames,
                    "post_warmup_decisions": post_warmup_decisions,
                    "episode_idx": ep_idx, "train_episode_return": ep_return,
                    "train_episode_decisions": ep_decisions, "train_episode_raw": ep_raw,
                    "completed_evals": sorted(completed_evals),
                }
                last_tmp = run_dir / "last.ckpt.pt.tmp"
                torch.save({"agent": agent.state_dict(), "runner": runner_state}, last_tmp)
                os.replace(last_tmp, run_dir / "last.ckpt.pt")
                last_ckpt_step = post_warmup_decisions

        # Final evaluation for custom budget_decisions smoke runs (or short custom budgets).
        final_label = live_raw_frames if budget_decisions is not None else (
            raw_checkpoints[-1] if raw_checkpoints else live_raw_frames
        )
        if final_label not in completed_evals and post_warmup_decisions > 0:
            t_e0 = time.perf_counter()
            rows, eval_envs = run_greedy_eval(
                agent, game_name, env_cfg, eval_envs, n_eval_eps, final_label,
                int(total_dec + 1), live_raw_frames, frames_dir=run_dir / "frames",
                live_dir=live_dir, meta_info={"run_id": run_id, "arm": arm, "schedule": schedule, "seed": seed},
            )
            for row in rows:
                eval_w.write(row)
            completed_evals.add(final_label)
            eval_wall_s += time.perf_counter() - t_e0
            save_checkpoint(str(final_label))

        save_checkpoint("last")
        lens_sha_end = agent.lens_sha256() if hasattr(agent, "lens_sha256") else None
        lens_unchanged = (lens_sha_post_warm == lens_sha_end)
        peak_vram_mb = (torch.cuda.max_memory_allocated() / (1024 ** 2)) if device == "cuda" else 0.0
        summary = {
            "run_id": run_id, "status": "completed", "arm": arm, "env": game_name, "schedule": schedule,
            "seed": seed, "post_warmup_raw_frames": live_raw_frames,
            "post_warmup_decisions": post_warmup_decisions,
            "warmup_raw_frames": warm_raw_frames,
            "train_wall_s_excluding_eval": train_wall_s,
            "eval_wall_s": eval_wall_s,
            "live_decisions_per_sec": (post_warmup_decisions / train_wall_s) if train_wall_s > 0 else 0.0,
            "live_raw_frames_per_sec": (live_raw_frames / train_wall_s) if train_wall_s > 0 else 0.0,
            "peak_gpu_memory_mb": peak_vram_mb,
            "lens_sha256": lens_sha_end, "lens_unchanged_since_freeze": bool(lens_unchanged),
            "shared_warmup_sha256": warm_sha,
            "memory_size_final": (int(agent.memory.size) if hasattr(agent, "memory")
                                  else (int(agent.size) if hasattr(agent, "size") else None)),
            "surprise_steps": int(getattr(agent, "surprise_steps", 0)),
            "surprise_openings": int(getattr(agent, "surprise_openings", 0)),
            "chapter_tags": int(getattr(agent, "chapter_tags", 0)),
            "surprise_time_pct": 100.0 * float(getattr(agent, "surprise_steps", 0)) / max(post_warmup_decisions, 1),
            "tidy_count": int(getattr(getattr(agent, "referee", None), "tidy_count", 0)),
            "cumulative_tidy_ms": float(getattr(getattr(agent, "referee", None), "cumulative_tidy_ms", 0.0)),
            "evicted_visits": int(getattr(agent.memory, "evicted_visits", 0)) if hasattr(agent, "memory") else None,
            "config_sha256_short": frozen_cfg_sha[:12], "git_commit": git_hash,
        }
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return {"run_dir": str(run_dir), "summary": summary}
    except Exception as exc:
        with open(run_dir / "FAILED.txt", "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')}\n{exc}\n{traceback.format_exc()}\n")
        (run_dir / "summary.json").write_text(json.dumps({
            "run_id": run_id, "status": "failed", "error": repr(exc), "git_commit": git_hash,
        }, indent=2), encoding="utf-8")
        raise
    finally:
        for w in writers:
            try:
                w.close()
            except Exception:
                pass
        for ev in eval_envs:
            if ev is not None:
                try:
                    ev.close()
                except Exception:
                    pass
        try:
            env_client.close()
        except Exception:
            pass


def hashlib_sha_dict(cfg: dict[str, Any]) -> str:
    import hashlib
    text = yaml.safe_dump(cfg, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _deep_merge_dict(base: dict, extra: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge_dict(out[k], v)
        else:
            out[k] = v
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--env", choices=["pong", "maze", "mario"], default=None)
    p.add_argument("--arm", default="GAR1")
    p.add_argument("--schedule", choices=["stationary", "aba_switch"], default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--config", action="append", default=[], help="Extra strict YAML override(s)")
    p.add_argument("--set", dest="sets", action="append", default=[], help="section.key=value overrides")
    p.add_argument("--budget", type=int, default=None, help="Post-warm-up raw frame budget cap")
    p.add_argument("--budget-decisions", type=int, default=None, help="Stop after N post-warm-up decisions")
    p.add_argument("--eval-episodes", type=int, default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--run-id", default=None)
    p.add_argument("--results-root", default=None)
    p.add_argument("--resume", default=None, help="Run directory containing last.ckpt.pt")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.arm == "GAR1_frozen" and not args.config and (REPO_ROOT / "configs" / "gar1_v1_frozen.yaml").exists():
        args.config.insert(0, str(REPO_ROOT / "configs" / "gar1_v1_frozen.yaml"))
    override_paths = args.config
    cfg = load_config(override_paths)
    arm_ov = ARM_OVERRIDES.get(args.arm)
    if arm_ov is None:
        raise ValueError(f"Unknown arm {args.arm!r}; choices: {sorted(ARM_OVERRIDES)}")
    # Merge arm override on top of config files while keeping strict schema validation:
    from gar.core.config import _deep_merge
    _deep_merge(cfg, arm_ov)
    for s in args.sets:
        if "=" not in s:
            raise ValueError(f"--set expects key=value, got {s}")
        key, val = s.split("=", 1)
        cur: dict = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            cur = cur[p]
        cur[parts[-1]] = yaml.safe_load(val)
    from gar.core.config import validate_config
    validate_config(cfg)
    cfg = resolve_env_defaults(cfg, env_name=args.env, schedule=args.schedule)
    if args.device:
        cfg["experiment"]["device"] = args.device
    device = cfg["experiment"]["device"]
    seed = args.seed if args.seed is not None else int(cfg["experiment"]["seed"])
    res = run_single(
        arm=args.arm, env_name=cfg["env"]["name"], schedule=cfg["env"]["schedule"], seed=seed,
        cfg=cfg, results_root=Path(args.results_root) if args.results_root else None,
        run_id=args.run_id, device=device, budget_raw_frames=args.budget,
        budget_decisions=args.budget_decisions, eval_episodes=args.eval_episodes, resume=args.resume,
    )
    print(json.dumps(res, indent=2))
    return 0


def _merge_overrides_list(items):
    out = {}
    for d in items:
        out = _deep_merge_dict(out, d or {})
    return out


if __name__ == "__main__":
    raise SystemExit(main())
