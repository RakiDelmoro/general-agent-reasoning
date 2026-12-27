"""Phase A smoke benchmark suite: Pong, Maze, and Mario (when venv ready)."""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
from environments.worker_client import WorkerClient
from experiments.run_train import load_or_generate_shared_warmup, run_single
from gar.core.config import load_config, validate_config
from experiments.run_train import resolve_env_defaults


def _assert_no_leftover_workers() -> int:
    import psutil
    leftovers = []
    for p in psutil.process_iter(["pid", "cmdline"]):
        cmd = " ".join(p.info.get("cmdline") or [])
        if "environments.worker_protocol" in cmd and int(p.info["pid"]) != os_getpid():
            leftovers.append((p.info["pid"], cmd[:120]))
    assert not leftovers, f"Leftover worker subprocesses after smoke: {leftovers}"
    return 0


def os_getpid() -> int:
    import os
    return os.getpid()


def main() -> int:
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        cap = torch.cuda.get_device_capability(0)
        a = torch.randn(1024, 1024, device="cuda")
        b = (a @ a).sum().item()
        torch.cuda.synchronize()
        cuda_info = {
            "torch_version": torch.__version__, "torch_cuda_version": torch.version.cuda,
            "cuda_available": True, "device_name": torch.cuda.get_device_name(0),
            "capability": list(cap), "multi_processor_count": props.multi_processor_count,
            "total_vram_mb": props.total_memory / (1024 ** 2), "matmul_checksum": b,
        }
        print(json.dumps({"cuda_info": cuda_info}, indent=2), flush=True)
    else:
        cuda_info = {"cuda_available": False, "torch_version": torch.__version__}

    env_paths = json.loads((REPO_ROOT / "env_paths.json").read_text())
    targets = [("pong", "GAR1"), ("pong", "MFEC"), ("maze", "GAR1")]
    if env_paths.get("mario_python"):
        targets.append(("mario", "GAR1"))

    runs = []
    for env_name, arm in targets:
        print(f"\n=== SMOKE {env_name} / {arm} ===", flush=True)
        base = load_config()
        cfg = resolve_env_defaults(base, env_name=env_name, schedule="stationary")
        cfg["experiment"]["name"] = f"phaseA_smoke_{env_name}_{arm}"
        validate_config(cfg)
        run_id = f"phaseA_smoke_{env_name}_{arm}_s0"
        t0 = time.perf_counter()
        res = run_single(
            arm=arm, env_name=env_name, schedule="stationary", seed=0, cfg=cfg,
            results_root=REPO_ROOT / "results", run_id=run_id, device="cuda" if cuda_info["cuda_available"] else "cpu",
            budget_decisions=5000, eval_episodes=5, timeout=60.0,
        )
        wall_total = time.perf_counter() - t0
        run_dir = Path(res["run_dir"])
        s = res["summary"]
        s["wall_total_including_eval_and_warmup_s"] = wall_total
        s["run_dir"] = str(run_dir)

        # Load checkpoint via weights_only=True to verify checkpoint format contract.
        ckpt_files = sorted(run_dir.glob("ckpt_*.pt"))
        ckpt_loaded_ok = False
        if ckpt_files:
            payload = torch.load(ckpt_files[0], weights_only=True)
            ckpt_loaded_ok = isinstance(payload, dict) and "agent" in payload
        s["ckpt_weights_only_load_ok"] = ckpt_loaded_ok

        # Memory invariants from checkpointed agent tensors.
        if ckpt_files and s["memory_size_final"] is not None:
            mem_sd = payload["agent"]["memory"]
            n_sum = int(mem_sd["n"][: mem_sd["size"]].sum().item())
            s["memory_n_sum_active"] = n_sum
            s["memory_evicted_visits"] = int(mem_sd["evicted_visits"])
            s["memory_total_writes"] = int(mem_sd["total_writes"])
            s["visit_conservation_bound_holds"] = (n_sum + int(mem_sd["evicted_visits"])) <= int(mem_sd["total_writes"])

        (run_dir / "summary.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
        _assert_no_leftover_workers()
        print(json.dumps({k: s[k] for k in (
            "arm", "env", "post_warmup_decisions", "post_warmup_raw_frames",
            "live_decisions_per_sec", "live_raw_frames_per_sec", "peak_gpu_memory_mb",
            "lens_unchanged_since_freeze", "memory_size_final", "surprise_time_pct",
            "tidy_count", "cumulative_tidy_ms",
        )}, indent=2), flush=True)
        runs.append(s)

    # Shared warm-up and lens hash equality across Pong GAR1 and Pong MFEC.
    p_gar1 = next(s for s in runs if s["env"] == "pong" and s["arm"] == "GAR1")
    p_mfec = next(s for s in runs if s["env"] == "pong" and s["arm"] == "MFEC")
    assert p_gar1["shared_warmup_sha256"] == p_mfec["shared_warmup_sha256"]
    assert p_gar1["lens_sha256"] == p_mfec["lens_sha256"], (p_gar1["lens_sha256"], p_mfec["lens_sha256"])
    assert all(s["lens_unchanged_since_freeze"] for s in runs)

    _assert_no_leftover_workers()
    out = {"cuda_info": cuda_info, "runs": runs, "shared_pong_lens_sha256": p_gar1["lens_sha256"],
           "shared_pong_warmup_sha256": p_gar1["shared_warmup_sha256"], "leftover_workers": 0}
    (REPO_ROOT / "results" / "phase_a_smoke_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nSMOKE SUITE PASSED", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
