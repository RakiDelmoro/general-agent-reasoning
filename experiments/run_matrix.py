"""Sequential (default parallel=1) matrix runner with cross-arm lens-hash checks."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def run_one_cell(args_tuple) -> dict:
    env_name, arm, schedule, seed, budget, config_paths, extra_sets, device = args_tuple
    cmd = [
        sys.executable, "-m", "experiments.run_train", "--env", env_name, "--arm", arm,
        "--schedule", schedule, "--seed", str(seed), "--device", device,
    ]
    if budget is not None:
        cmd += ["--budget", str(budget)]
    for p in config_paths:
        cmd += ["--config", str(p)]
    for s in extra_sets:
        cmd += ["--set", s]
    proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True)
    return {
        "env": env_name, "arm": arm, "schedule": schedule, "seed": seed,
        "returncode": proc.returncode,
        "stdout_tail": proc.stdout[-2000:], "stderr_tail": proc.stderr[-2000:],
    }


def verify_lens_hashes(results_root: Path, env_name: str, seed: int) -> dict[int, str]:
    """Assert lens hashes match across feature arms of the same (env, seed)."""
    by_meta_seed: dict[int, str] = {}
    for meta_path in Path(results_root).glob("*/run_meta.json"):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("env") != env_name or meta.get("seed") != seed:
            continue
        summary_path = meta_path.parent / "summary.json"
        if summary_path.exists():
            s = json.loads(summary_path.read_text(encoding="utf-8"))
            if s.get("status") != "completed":
                continue
        lhash = meta.get("lens_sha256")
        if not lhash:
            continue  # non-feature prior baseline without a lens
        warm_sha = meta.get("shared_warmup_sha256")
        key = (warm_sha,)  # group by exact shared warm-up file
        if warm_sha in by_meta_seed and by_meta_seed[warm_sha] != lhash:
            raise AssertionError(
                f"Lens hash mismatch for env={env_name} seed={seed} warm={warm_sha}: "
                f"{by_meta_seed[warm_sha]} != {lhash} (run {meta['run_id']})"
            )
        by_meta_seed[warm_sha] = lhash
    return by_meta_seed


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="pong", choices=["pong", "maze", "mario"])
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--schedules", nargs="+", default=["stationary"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--budget", type=int, default=None)
    p.add_argument("--parallel", type=int, default=1, help="Concurrent runs (default 1: 16GB RAM rule)")
    p.add_argument("--config", action="append", default=[])
    p.add_argument("--set", dest="sets", action="append", default=[])
    p.add_argument("--device", default="cuda")
    args = p.parse_args(argv)

    cells = [
        (args.env, arm, sch, seed, args.budget, args.config, args.sets, args.device)
        for sch in args.schedules for seed in args.seeds for arm in args.arms
    ]
    results = []
    if args.parallel <= 1:
        for c in cells:
            r = run_one_cell(c)
            print(json.dumps({k: r[k] for k in ("env", "arm", "schedule", "seed", "returncode")}), flush=True)
            if r["returncode"] != 0:
                print(r["stderr_tail"], file=sys.stderr, flush=True)
            results.append(r)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.parallel) as ex:
            for r in ex.map(run_one_cell, cells):
                results.append(r)
                print(json.dumps({k: r[k] for k in ("env", "arm", "schedule", "seed", "returncode")}), flush=True)

    lens_checks = {}
    for seed in sorted(set(args.seeds)):
        lens_checks[seed] = verify_lens_hashes(REPO_ROOT / "results", args.env, seed)
    failed = [r for r in results if r["returncode"] != 0]
    print(json.dumps({"n_cells": len(results), "n_failed": len(failed), "lens_hashes_by_warmup": lens_checks}, indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
