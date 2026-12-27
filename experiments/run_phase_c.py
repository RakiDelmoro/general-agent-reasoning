"""Phase C pre-registered matrix runner for Pong (sequential, parallel=1, resumable).

Implements Option A agreed with the researcher:
- Frozen config: configs/gar1_v1_frozen.yaml (never edited after freeze).
- Test seeds [0, 1, 2] (first wave; [3, 4] only by later explicit wave).
- Budgets: post-warm-up raw frames [25k, 50k, 100k, 250k] via run_train.py checkpoints.
- Greedy eval: 5 full episodes on separate persistent eval_env instances at fixed eval seeds
  [7000..7004] (handled inside run_train.py / run_greedy_eval).

Cell ordering (pre-declared in docs/experiments/phase-c/pre_declaration.md BEFORE any run):
1. Stationary Priority-1 interleaved BY SEED (so matched-n_seed H1 comparisons exist early):
   seed in [0,1,2]: arm in [GAR1_frozen, Pure_RuleBook_RLS, Random, MFEC, no_surprise_no_consol]
2. A->B->A (aba_switch) Priority-1 interleaved BY SEED (H2 vs H1 on test seeds):
   seed in [0,1,2]: arm in [GAR1_frozen, no_surprise_no_consol, Pure_RuleBook_RLS, MFEC, Random]
3. Priority-2 stationary (if wall budget remains):
   seed in [0,1,2]: arm in [no_surprise_with_consol, Pure_Scrapbook, GAR1_no_consolidation, GAR1_fixed_beta]

Never edits frozen config, never tunes on test seeds, never overwrites failed runs.
"""
from __future__ import annotations

import argparse
import csv
import json
import signal
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.run_matrix import verify_lens_hashes
from experiments.utils import git_commit, git_dirty, sha256_file

P1_STATIONARY_ORDER = ["GAR1_frozen", "Pure_RuleBook_RLS", "Random", "MFEC", "no_surprise_no_consol"]
P1_ABA_ORDER = ["GAR1_frozen", "no_surprise_no_consol", "Pure_RuleBook_RLS", "MFEC", "Random"]
P2_STATIONARY_ORDER = ["no_surprise_with_consol", "Pure_Scrapbook", "GAR1_no_consolidation", "GAR1_fixed_beta"]
BUDGETS_RAW = [25000, 50000, 100000, 250000]


def build_cell_plan(seeds: list[int], waves: list[str]) -> list[dict]:
    cells: list[dict] = []
    for wave in waves:
        if wave == "stat_p1":
            for seed in seeds:
                for arm in P1_STATIONARY_ORDER:
                    cells.append({"wave": wave, "arm": arm, "schedule": "stationary", "seed": seed})
        elif wave == "aba_p1":
            for seed in seeds:
                for arm in P1_ABA_ORDER:
                    cells.append({"wave": wave, "arm": arm, "schedule": "aba_switch", "seed": seed})
        elif wave == "stat_p2":
            for seed in seeds:
                for arm in P2_STATIONARY_ORDER:
                    cells.append({"wave": wave, "arm": arm, "schedule": "stationary", "seed": seed})
        else:
            raise ValueError(f"Unknown wave {wave!r}; choices: stat_p1, aba_p1, stat_p2")
    for i, c in enumerate(cells):
        c["index"] = i
        c["env"] = "pong"
        c["run_id"] = f"phaseC_pong_{c['arm']}_{c['schedule']}_s{c['seed']}"
    return cells


def _read_status_map(run_dir: Path) -> dict:
    out = {}
    sp = run_dir / "summary.json"
    if sp.exists():
        try:
            s = json.loads(sp.read_text())
            out["summary_status"] = s.get("status")
            out["summary_post_warmup_raw_frames"] = s.get("post_warmup_raw_frames")
        except Exception:
            pass
    live_p = run_dir / "live" / "status.json"
    if live_p.exists():
        try:
            lv = json.loads(live_p.read_text())
            out["live_raw_frames"] = lv.get("live_raw_frames")
            out["live_decisions"] = lv.get("post_warmup_decisions")
        except Exception:
            pass
    ep_csv = run_dir / "eval_checkpoints.csv"
    if ep_csv.exists():
        try:
            with ep_csv.open("r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            done_b = sorted({int(float(r["budget_target_raw_frames"])) for r in rows if r.get("budget_target_raw_frames")})
            out["completed_budget_targets"] = done_b
        except Exception:
            pass
    return out


def write_matrix_status(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def run_matrix_cells(cells: list[dict], wall_cap_min: float, per_cell_cap_min: float,
                     device: str, config_path: Path, state_dir: Path) -> dict:
    state_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = state_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    status_path = state_dir / "matrix_status.json"
    frozen_sha = sha256_file(config_path)

    # Reuse already-completed runs if resuming this script.
    for c in cells:
        rd = REPO_ROOT / "results" / c["run_id"]
        sp = rd / "summary.json"
        if sp.exists():
            try:
                s = json.loads(sp.read_text())
                c["status"] = "completed" if s.get("status") == "completed" else "pending"
                c.update(_read_status_map(rd))
            except Exception:
                c["status"] = "pending"
        else:
            ck = rd / "last.ckpt.pt"
            c["status"] = "pending"
            if ck.exists():
                c["resumable"] = True
            c.update(_read_status_map(rd))
        c.setdefault("completed_budget_targets", [])

    t_start = time.perf_counter()
    overall = {
        "started_at_epoch": time.time(), "wall_cap_min": wall_cap_min, "per_cell_cap_min": per_cell_cap_min,
        "git_commit": git_commit(), "git_dirty_at_start": git_dirty(),
        "frozen_config": str(config_path.relative_to(REPO_ROOT)), "frozen_config_sha256": frozen_sha,
        "budgets_raw_frames": BUDGETS_RAW, "eval_episodes": 5, "eval_seeds": [7000, 7001, 7002, 7003, 7004],
        "protocol_note": "Budgets are POST-WARM-UP live raw frames after shared 2,000-transition warm-up.",
        "parallel": 1, "device": device,
    }

    def snapshot_status(active_idx=None, finished_reason=None) -> dict:
        elapsed_min = (time.perf_counter() - t_start) / 60.0
        counts = {}
        for c in cells:
            counts[c["status"]] = counts.get(c["status"], 0) + 1
        payload = {
            **overall, "elapsed_min": round(elapsed_min, 2),
            "active_cell_index": active_idx, "finished_reason": finished_reason,
            "counts_by_status": counts, "cells": cells,
        }
        write_matrix_status(status_path, payload)
        return payload

    snapshot_status()
    for c in cells:
        idx = c["index"]
        elapsed_min = (time.perf_counter() - t_start) / 60.0
        if elapsed_min >= wall_cap_min:
            print(json.dumps({"event": "wall_cap_reached_before_cell", "cell_index": idx,
                              "elapsed_min": round(elapsed_min, 2)}), flush=True)
            break
        if c["status"] == "completed":
            continue

        rd = REPO_ROOT / "results" / c["run_id"]
        c["status"] = "running"
        c["started_elapsed_min"] = round(elapsed_min, 2)
        remaining_min = wall_cap_min - elapsed_min
        this_timeout_s = int(min(per_cell_cap_min * 60.0, max(120.0, remaining_min * 60.0 + 30.0)))

        base_run_id = f"phaseC_pong_{c['arm']}_{c['schedule']}_s{c['seed']}"
        if rd.exists() and not (rd / "last.ckpt.pt").exists():
            # A pre-checkpoint failure folder exists: never overwrite it — allocate a fresh run_id.
            n = 1
            while (REPO_ROOT / "results" / f"{base_run_id}_r{n}").exists():
                n += 1
            c["run_id"] = f"{base_run_id}_r{n}"
            rd = REPO_ROOT / "results" / c["run_id"]
        cmd = [
            sys.executable, "-u", "-m", "experiments.run_train",
            "--env", "pong", "--arm", c["arm"], "--schedule", c["schedule"],
            "--seed", str(c["seed"]), "--device", device,
            "--config", str(config_path), "--run-id", c["run_id"],
        ]
        if (rd / "last.ckpt.pt").exists():
            cmd += ["--resume", str(rd)]
            c["resumed_from_checkpoint"] = True

        log_path = logs_dir / f"{c['run_id']}.log"
        print(json.dumps({"event": "cell_start", "index": idx, "arm": c["arm"],
                          "schedule": c["schedule"], "seed": c["seed"], "elapsed_min": round(elapsed_min, 2)}), flush=True)
        snapshot_status(active_idx=idx)

        t_cell = time.perf_counter()
        timed_out = False
        interrupted_sig: list[int] = []

        def _on_signal(signum, _frame):
            interrupted_sig.append(signum)
            if active["proc"] is not None and active["proc"].poll() is None:
                active["proc"].terminate()

        active: dict = {"proc": None}
        prev_term = signal.signal(signal.SIGTERM, _on_signal)
        prev_int = signal.signal(signal.SIGINT, _on_signal)
        try:
            with log_path.open("w", encoding="utf-8") as lf:
                proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), stdout=lf, stderr=subprocess.STDOUT)
                active["proc"] = proc
                try:
                    while proc.poll() is None:
                        if (time.perf_counter() - t_cell) > this_timeout_s:
                            timed_out = True
                            proc.terminate()
                            try:
                                proc.wait(timeout=20)
                            except subprocess.TimeoutExpired:
                                proc.kill()
                            break
                        if interrupted_sig:
                            try:
                                proc.wait(timeout=20)
                            except subprocess.TimeoutExpired:
                                proc.kill()
                            break
                        time.sleep(2.0)
                finally:
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait(timeout=10)
                    active["proc"] = None
        finally:
            signal.signal(signal.SIGTERM, prev_term)
            signal.signal(signal.SIGINT, prev_int)
        if interrupted_sig:
            c["status"] = "cap_interrupted_resumable" if (rd / "last.ckpt.pt").exists() else "interrupted_before_ckpt"
            snapshot_status()
            print(json.dumps({"event": "matrix_stopped_by_signal", "signum": interrupted_sig[0], "run_id": c["run_id"]}), flush=True)
            return snapshot_status(active_idx=None, finished_reason="stopped_by_signal_children_reaped")

        c["elapsed_cell_min"] = round((time.perf_counter() - t_cell) / 60.0, 2)
        c.update(_read_status_map(rd))
        sp = rd / "summary.json"
        summary = json.loads(sp.read_text()) if sp.exists() else {}
        if timed_out:
            c["status"] = "cap_interrupted_resumable" if (rd / "last.ckpt.pt").exists() else "failed_timeout"
            (rd / "CAP_INTERRUPTED.txt").write_text(
                f"Interrupted by per-cell/overall wall-clock cap after {c['elapsed_cell_min']} min. "
                f"Checkpoints and logged completed eval budgets are preserved; resume via --resume or re-running run_phase_c.py. "
                f"Never silently overwritten.\n",
                encoding="utf-8",
            )
        elif proc.returncode == 0 and summary.get("status") == "completed":
            c["status"] = "completed"
            # Cross-arm lens hash integrity check on same shared warm-up (raises loudly on mismatch).
            verify_lens_hashes(REPO_ROOT / "results", "pong", c["seed"])
        else:
            c["status"] = "failed"
            c["returncode"] = proc.returncode

        print(json.dumps({"event": "cell_finished", "index": idx, "arm": c["arm"], "schedule": c["schedule"],
                          "seed": c["seed"], "status": c["status"], "elapsed_cell_min": c["elapsed_cell_min"],
                          "completed_budgets": c.get("completed_budget_targets", [])}), flush=True)
        snapshot_status()

    payload = snapshot_status(active_idx=None, finished_reason="all_planned_cells_finished_or_wall_cap_reached")
    print(json.dumps({"event": "matrix_done", "elapsed_min": payload["elapsed_min"], "counts": payload["counts_by_status"]}), flush=True)
    return payload


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--waves", nargs="+", default=["stat_p1", "aba_p1", "stat_p2"],
                   choices=["stat_p1", "aba_p1", "stat_p2"])
    p.add_argument("--wall-cap-min", type=float, default=225.0, help="Overall wall-clock budget cap in minutes (default 225)")
    p.add_argument("--per-cell-cap-min", type=float, default=45.0, help="Per-cell hard wall-clock cap in minutes")
    p.add_argument("--device", default="cuda")
    p.add_argument("--config", default=str(REPO_ROOT / "configs" / "gar1_v1_frozen.yaml"))
    p.add_argument("--state-dir", default=str(REPO_ROOT / "results" / "phase_c"))
    args = p.parse_args(argv)
    cfg_path = Path(args.config).resolve()
    cells = build_cell_plan(args.seeds, args.waves)
    run_matrix_cells(cells, args.wall_cap_min, args.per_cell_cap_min, args.device, cfg_path, Path(args.state_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
