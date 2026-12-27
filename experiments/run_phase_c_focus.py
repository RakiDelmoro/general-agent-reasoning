"""Targeted Phase C cutover runner (researcher-approved priority queue, Option A).

Queue (pre-declared before test seeds 1/2 and aba_switch ran):
  Stage 1 (H1 complete 3-seed core table on stationary):
    for seed in [1, 2], arm in [GAR1_frozen, Pure_RuleBook_RLS, MFEC, Random]:
      run stationary to 250k post-warm-up raw frames (checkpoints 25k/50k/100k/250k).
  Stage 2 (H2 initial A->B->A comparison):
    for seed in [0, 1], arm in [GAR1_frozen, no_surprise_no_consol]:
      run aba_switch to 250k post-warm-up raw frames.

Never re-runs a cell that already has a valid completed run on disk (including
suffix run_ids such as _s0_r1). Never deletes or overwrites failed/invalid runs.
Never modifies gar/core or configs/gar1_v1_frozen.yaml.

Optional graceful handoff from an already-running Wave 1 matrix process:
when ``--handoff-pid`` is supplied, this process watches the Wave 1 child
``run_train`` process for the specified cell until it crosses into its final
checkpoint (live_raw_frames >= 249000 post-warm-up), sends SIGSTOP to ONLY the
Wave 1 parent queue process (so the current run_train finishes all evals and
closes all workers normally), waits for that child to exit, then sends SIGTERM
+ SIGCONT to the paused parent and verifies no worker children remain.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import psutil

REPO_ROOT = Path(__file__).resolve().parents[1]
FROZEN_CONFIG = REPO_ROOT / "configs" / "gar1_v1_frozen.yaml"
BUDGETS_RAW = [25000, 50000, 100000, 250000]


def build_focus_cells() -> list[dict]:
    cells: list[dict] = []
    for seed in (1, 2):
        for arm in ("GAR1_frozen", "Pure_RuleBook_RLS", "MFEC", "Random"):
            cells.append({"wave": "h1_core_stat", "arm": arm, "schedule": "stationary", "seed": seed})
    for seed in (0, 1):
        for arm in ("GAR1_frozen", "no_surprise_no_consol"):
            cells.append({"wave": "h2_aba_pair", "arm": arm, "schedule": "aba_switch", "seed": seed})
    for i, c in enumerate(cells):
        c["index"] = i
        c["base_run_id"] = f"phaseC_pong_{c['arm']}_{c['schedule']}_s{c['seed']}"
        c["run_id"] = c["base_run_id"]
        c["status"] = "pending"
        c["completed_budget_targets"] = []
    return cells


def _valid_completed_dir(d: Path, arm: str, schedule: str, seed: int) -> bool:
    if (d / "INVALID_REASON.txt").exists() or (d / "CAP_INTERRUPTED.txt").exists():
        return False
    sp, mp = d / "summary.json", d / "run_meta.json"
    if not (sp.exists() and mp.exists()):
        return False
    try:
        s = json.loads(sp.read_text(encoding="utf-8"))
        m = json.loads(mp.read_text(encoding="utf-8"))
    except Exception:
        return False
    return (
        s.get("status") == "completed"
        and m.get("arm") == arm and m.get("schedule") == schedule and int(m.get("seed", -1)) == int(seed)
        and m.get("env") == "pong"
    )


def find_completed_run(results_root: Path, arm: str, schedule: str, seed: int) -> Path | None:
    candidates = []
    for d in results_root.glob("phaseC_pong_*"):
        if d.is_dir() and _valid_completed_dir(d, arm, schedule, seed):
            candidates.append(d)
    if not candidates:
        return None
    return max(candidates, key=lambda p: (p / "summary.json").stat().st_mtime)


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _write_status(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def find_old_matrix_pid() -> int | None:
    me = os.getpid()
    for p in psutil.process_iter(["pid", "cmdline"]):
        try:
            cmd = p.info["cmdline"] or []
        except Exception:
            continue
        if p.info["pid"] == me:
            continue
        if "experiments.run_phase_c" in cmd:
            return int(p.info["pid"])
    return None


def _live_train_children(old_pid: int, run_id: str) -> list[psutil.Process]:
    try:
        parent = psutil.Process(old_pid)
    except psutil.NoSuchProcess:
        return []
    out = []
    try:
        children = parent.children(recursive=True)
    except psutil.NoSuchProcess:
        return []
    for ch in children:
        try:
            cmd = ch.cmdline()
            if "experiments.run_train" in cmd and run_id in cmd and ch.is_running() and ch.status() != psutil.STATUS_ZOMBIE:
                out.append(ch)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return out


def graceful_handoff_from_wave1(old_pid: int, wait_run_id: str, run_dir: Path, timeout_min: float = 45.0) -> dict:
    t0 = time.perf_counter()
    log = {"old_pid": old_pid, "wait_run_id": wait_run_id, "sigstop_sent": False}

    # 1. Wait until the target run reaches its final checkpoint eval (or summary already written).
    while True:
        if (time.perf_counter() - t0) / 60.0 > timeout_min:
            raise TimeoutError(f"Timed out waiting for {wait_run_id} to reach final checkpoint")
        summ = _read_json(run_dir / "summary.json")
        live = _read_json(run_dir / "live" / "status.json")
        live_raw = int(live.get("live_raw_frames", 0) or 0)
        if (summ.get("status") == "completed") or live_raw >= 249000:
            break
        if not psutil.pid_exists(old_pid):
            break
        time.sleep(2.0)

    # 2. Freeze ONLY the Wave 1 parent queue process so it cannot launch the next cell.
    if psutil.pid_exists(old_pid):
        try:
            os.kill(old_pid, signal.SIGSTOP)
            log["sigstop_sent"] = True
        except ProcessLookupError:
            pass
    log["sigstop_at_elapsed_min"] = round((time.perf_counter() - t0) / 60.0, 3)

    # 3. Wait for the active run_train child of the target run to exit cleanly (closes all workers in finally).
    deadline = time.perf_counter() + 15 * 60.0
    while time.perf_counter() < deadline:
        kids = _live_train_children(old_pid, wait_run_id)
        summ = _read_json(run_dir / "summary.json")
        if not kids and (summ.get("status") == "completed" or not psutil.pid_exists(old_pid)):
            break
        time.sleep(2.0)

    # Give already-exited run_train's finally-block grandchildren a moment to be reaped, then verify no live train/worker procs.
    time.sleep(3.0)
    leftover_workers = []
    if psutil.pid_exists(old_pid):
        try:
            for ch in psutil.Process(old_pid).children(recursive=True):
                if ch.is_running() and ch.status() != psutil.STATUS_ZOMBIE:
                    leftover_workers.append((ch.pid, ch.cmdline()[:3]))
                    ch.terminate()
        except psutil.NoSuchProcess:
            pass
    log["leftover_descendants_terminated"] = leftover_workers

    # Archive wave-1 matrix status without overwriting the original file.
    w1_status = REPO_ROOT / "results" / "phase_c" / "matrix_status.json"
    if w1_status.exists():
        archive = w1_status.with_name("matrix_status_wave1_at_cutover.json")
        shutil.copyfile(w1_status, archive)
        log["archived_wave1_status"] = str(archive)

    # 4. Release the stopped parent with SIGTERM (graceful handler writes status and exits) then SIGCONT.
    if psutil.pid_exists(old_pid):
        try:
            os.kill(old_pid, signal.SIGTERM)
            os.kill(old_pid, signal.SIGCONT)
        except ProcessLookupError:
            pass
        wait_exit_until = time.perf_counter() + 20.0
        while time.perf_counter() < wait_exit_until:
            try:
                p = psutil.Process(old_pid)
                if not p.is_running() or p.status() == psutil.STATUS_ZOMBIE:
                    break
            except psutil.NoSuchProcess:
                break
            time.sleep(0.5)
        if psutil.pid_exists(old_pid):
            try:
                p = psutil.Process(old_pid)
                if p.is_running() and p.status() != psutil.STATUS_ZOMBIE:
                    p.kill()
                    log["old_parent_sigkilled"] = True
            except psutil.NoSuchProcess:
                pass

    log["handoff_elapsed_s"] = round(time.perf_counter() - t0, 2)
    return log


def _read_status_map(run_dir: Path) -> dict:
    out: dict = {"completed_budget_targets": []}
    summ = _read_json(run_dir / "summary.json")
    if summ:
        out["summary_status"] = summ.get("status")
        out["summary_post_warmup_raw_frames"] = summ.get("post_warmup_raw_frames")
    live = _read_json(run_dir / "live" / "status.json")
    if live:
        out["live_raw_frames"] = live.get("live_raw_frames")
        out["live_decisions"] = live.get("post_warmup_decisions")
    ec = run_dir / "eval_checkpoints.csv"
    if ec.exists():
        done = set()
        for line in ec.read_text(encoding="utf-8").splitlines()[1:]:
            parts = line.split(",")
            if parts and parts[0].isdigit():
                done.add(int(parts[0]))
        out["completed_budget_targets"] = sorted(done)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wall-cap-min", type=float, default=205.0)
    ap.add_argument("--per-cell-cap-min", type=float, default=45.0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--config", default=str(FROZEN_CONFIG))
    ap.add_argument("--state-dir", default=str(REPO_ROOT / "results" / "phase_c_focus"))
    ap.add_argument("--handoff-pid", type=int, default=None)
    ap.add_argument("--handoff-run-id", default="phaseC_pong_no_surprise_no_consol_stationary_s0")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    config_path = Path(args.config)
    results_root = REPO_ROOT / "results"
    state_dir = Path(args.state_dir)
    logs_dir = state_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    status_path = state_dir / "matrix_status.json"

    cells = build_focus_cells()
    # Reconcile upfront with completed runs already on disk (never re-run completed cells).
    for c in cells:
        existing = find_completed_run(results_root, c["arm"], c["schedule"], c["seed"])
        if existing is not None:
            c["status"] = "completed"
            c["run_id"] = existing.name
            c.update(_read_status_map(existing))

    if args.dry_run:
        print(json.dumps({"cells": cells}, indent=2))
        return

    handoff_info = None
    if args.handoff_pid is not None:
        target_dir = results_root / args.handoff_run_id
        handoff_info = graceful_handoff_from_wave1(args.handoff_pid, args.handoff_run_id, target_dir)
        print(json.dumps({"event": "wave1_handoff_complete", **handoff_info}), flush=True)

    t_start = time.perf_counter()
    overall = {
        "started_at_epoch": time.time(), "wall_cap_min": args.wall_cap_min, "per_cell_cap_min": args.per_cell_cap_min,
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), text=True).strip(),
        "git_dirty_at_start": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=str(REPO_ROOT), text=True).strip()),
        "frozen_config": str(config_path.relative_to(REPO_ROOT)), "frozen_config_sha256": _sha256_file(config_path),
        "budgets_raw_frames": BUDGETS_RAW, "eval_episodes": 5, "eval_seeds": [7000, 7001, 7002, 7003, 7004],
        "protocol_note": "Targeted cutover (researcher-approved Option A): post-warm-up raw frames after shared 2,000-transition warm-up. Wave-1 cells reconciled with completed runs on disk.",
        "parallel": 1, "device": args.device, "handoff_info": handoff_info,
    }

    def snapshot(active_idx=None, finished_reason=None):
        elapsed_min = (time.perf_counter() - t_start) / 60.0
        counts: dict[str, int] = {}
        for c in cells:
            counts[c["status"]] = counts.get(c["status"], 0) + 1
        payload = {
            **overall, "elapsed_min": round(elapsed_min, 2), "active_cell_index": active_idx,
            "finished_reason": finished_reason, "counts_by_status": counts, "cells": cells,
        }
        _write_status(status_path, payload)
        return payload

    snapshot()
    finished_reason = "all_focus_cells_completed"
    for c in cells:
        if c["status"] == "completed":
            continue
        elapsed_min = (time.perf_counter() - t_start) / 60.0
        if elapsed_min >= args.wall_cap_min:
            finished_reason = "wall_cap_reached_between_cells"
            break

        # Re-check disk right before running in case another run completed it.
        existing = find_completed_run(results_root, c["arm"], c["schedule"], c["seed"])
        if existing is not None:
            c["status"] = "completed"
            c["run_id"] = existing.name
            c.update(_read_status_map(existing))
            snapshot()
            continue

        base = c["base_run_id"]
        rd = results_root / base
        if rd.exists() and not (rd / "last.ckpt.pt").exists():
            n = 1
            while (results_root / f"{base}_r{n}").exists():
                n += 1
            rd = results_root / f"{base}_r{n}"
        c["run_id"] = rd.name

        cmd = [
            sys.executable, "-u", "-m", "experiments.run_train",
            "--env", "pong", "--arm", c["arm"], "--schedule", c["schedule"],
            "--seed", str(c["seed"]), "--device", args.device,
            "--config", str(config_path), "--run-id", rd.name,
        ]
        if (rd / "last.ckpt.pt").exists() and not (rd / "INVALID_REASON.txt").exists():
            cmd += ["--resume", str(rd)]
            c["resumed_from_checkpoint"] = True

        c["status"] = "running"
        c["started_elapsed_min"] = round(elapsed_min, 2)
        active_idx = c["index"]
        snapshot(active_idx=active_idx)
        print(json.dumps({"event": "cell_start", "index": active_idx, "arm": c["arm"], "schedule": c["schedule"], "seed": c["seed"]}), flush=True)

        remaining_min = args.wall_cap_min - elapsed_min
        this_timeout_s = int(min(args.per_cell_cap_min * 60.0, max(120.0, remaining_min * 60.0 + 30.0)))
        t_cell = time.perf_counter()
        timed_out = False
        interrupted: list[int] = []

        log_path = logs_dir / f"{rd.name}.log"
        with log_path.open("w", encoding="utf-8") as lf:
            proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), stdout=lf, stderr=subprocess.STDOUT)

            def _on_signal(signum, _frame):
                interrupted.append(signum)
                if proc.poll() is None:
                    proc.terminate()

            prev_t = signal.signal(signal.SIGTERM, _on_signal)
            prev_i = signal.signal(signal.SIGINT, _on_signal)
            try:
                while proc.poll() is None:
                    if (time.perf_counter() - t_cell) > this_timeout_s:
                        timed_out = True
                        proc.terminate()
                        break
                    if interrupted:
                        proc.terminate()
                        break
                    time.sleep(2.0)
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    # Reap process group / children to guarantee no orphans.
                    try:
                        for ch in psutil.Process(proc.pid).children(recursive=True):
                            ch.kill()
                    except Exception:
                        pass
                    proc.kill()
                    proc.wait(timeout=10)
            finally:
                signal.signal(signal.SIGTERM, prev_t)
                signal.signal(signal.SIGINT, prev_i)

        c["elapsed_cell_min"] = round((time.perf_counter() - t_cell) / 60.0, 2)
        c.update(_read_status_map(rd))
        summary = _read_json(rd / "summary.json")
        if interrupted:
            c["status"] = "cap_interrupted_resumable" if (rd / "last.ckpt.pt").exists() else "interrupted_before_ckpt"
            snapshot(active_idx=None, finished_reason="stopped_by_signal_children_reaped")
            return
        if timed_out:
            c["status"] = "cap_interrupted_resumable" if (rd / "last.ckpt.pt").exists() else "failed_timeout"
            (rd / "CAP_INTERRUPTED.txt").write_text(
                f"Interrupted by wall cap after {c['elapsed_cell_min']} min; completed eval budgets and last.ckpt.pt preserved.\n",
                encoding="utf-8",
            )
            finished_reason = "cell_cap_timeout"
            snapshot(active_idx=None, finished_reason=finished_reason)
            break
        if proc.returncode == 0 and summary.get("status") == "completed":
            c["status"] = "completed"
        else:
            c["status"] = "failed"
            finished_reason = f"cell_failed_rc_{proc.returncode}"
            snapshot(active_idx=None, finished_reason=finished_reason)
            break
        snapshot(active_idx=None)

    snapshot(active_idx=None, finished_reason=finished_reason)
    print(json.dumps({"event": "focus_matrix_finished", "reason": finished_reason}), flush=True)


def _sha256_file(path: Path) -> str:
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    main()
