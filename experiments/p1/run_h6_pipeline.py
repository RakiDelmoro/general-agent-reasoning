"""End-to-end H6 MFEC-on-Pong pipeline: validate -> commit & push frozen YAMLs -> test.

Run inside the agent .venv. Never touches results/ paths in git (only configs/perception/*.yaml).
Exits non-zero if validation fails or frozen configs cannot be committed and pushed cleanly.
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import torch

from experiments.p1.run_mfec_validation import FROZEN_DIR, TUNED_ARMS, phase_test, phase_validate

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def run_cmd(args: list[str]) -> str:
    r = subprocess.run(args, cwd=REPO_ROOT, capture_output=True, text=True, check=True)
    return r.stdout.strip()


def main() -> None:
    torch.set_num_threads(4)
    t0 = time.time()
    print("[pipeline] Starting H6 validation phase (seeds 101, 102 ONLY)...", flush=True)
    phase_validate("cpu")

    yaml_files = [str((FROZEN_DIR / f"mfec_frozen_{a}.yaml").relative_to(REPO_ROOT)) for a in TUNED_ARMS]
    for rel in yaml_files:
        if not (REPO_ROOT / rel).is_file():
            raise RuntimeError(f"Expected frozen YAML missing after validation: {rel}")

    print("[pipeline] Committing frozen per-arm YAML configs and pushing to origin main BEFORE any test seed runs...", flush=True)
    run_cmd(["git", "add", "--"] + yaml_files)
    diff_cached = subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=REPO_ROOT)
    if diff_cached.returncode != 0:
        run_cmd([
            "git", "-c", "user.name=Raki Delmoro", "-c", "user.email=rakidelmoro@hotmail.com",
            "commit", "-m", "H6 MFEC freeze: validation-selected merge_dist and sigma_k (seeds 101,102) before test seeds",
        ])
    run_cmd(["git", "push", "origin", "main"])
    status = run_cmd(["git", "status", "--porcelain", "--untracked-files=all"])
    if status.strip() != "":
        raise RuntimeError(f"Working tree not clean after freeze commit/push:\n{status}")

    print(f"[pipeline] Freeze pushed. Starting test phase after {(time.time() - t0)/60:.1f} min...", flush=True)
    phase_test("cpu", wall_cap_min=170.0)
    print(f"[pipeline] All H6 phases finished in {(time.time() - t0)/60:.1f} min.", flush=True)


if __name__ == "__main__":
    main()
