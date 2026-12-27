"""Generate Phase A plots/tables strictly from logged smoke CSV/JSONL files."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    summary = json.loads((REPO_ROOT / "results" / "phase_a_smoke_summary.json").read_text())
    runs = summary["runs"]
    reports = REPO_ROOT / "reports"
    tables = reports / "tables"
    tables.mkdir(parents=True, exist_ok=True)

    fields = [
        "env", "arm", "seed", "post_warmup_decisions", "post_warmup_raw_frames",
        "train_wall_s_excluding_eval", "eval_wall_s", "live_decisions_per_sec",
        "live_raw_frames_per_sec", "peak_gpu_memory_mb", "memory_size_final",
        "surprise_time_pct", "surprise_openings", "chapter_tags", "tidy_count",
        "cumulative_tidy_ms", "lens_unchanged_since_freeze", "ckpt_weights_only_load_ok",
    ]
    with (tables / "phase_a_smoke_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in runs:
            w.writerow(r)

    p_gar1 = next(r for r in runs if r["env"] == "pong" and r["arm"] == "GAR1")
    p_mfec = next(r for r in runs if r["env"] == "pong" and r["arm"] == "MFEC")
    run_dir_g = Path(p_gar1["run_dir"])
    run_dir_m = Path(p_mfec["run_dir"])

    fig, axes = plt.subplots(3, 1, figsize=(10, 11))

    eps_g_path = run_dir_g / "episodes.csv"
    if eps_g_path.exists():
        with eps_g_path.open() as f:
            rows = list(csv.DictReader(f))
        xs = [float(r["post_warmup_raw_frames"]) for r in rows]
        ys = [float(r["agent_return"]) for r in rows]
        axes[0].plot(xs, ys, marker="o", ms=3, lw=1, label="GAR1 train episode return")
    axes[0].set_title("Pong GAR1 online training episode return (logged episodes.csv; smoke only, seed 0)")
    axes[0].set_xlabel("Post-warm-up live raw frames")
    axes[0].set_ylabel("Native ALE episode reward")
    axes[0].legend()

    mrows = []
    with (run_dir_g / "metrics_steps.jsonl").open() as f:
        for line in f:
            if line.strip():
                mrows.append(json.loads(line))
    if mrows:
        xs = [r["post_warmup_raw_frames"] for r in mrows]
        ys = [r["s_fast"] for r in mrows]
        axes[1].plot(xs, ys, lw=1, color="tab:blue", label="s_fast (logged every 10 decisions + events)")
        axes[1].axhline(2.5, color="tab:red", ls="--", lw=1, label="open_thresh=2.5")
        in_span = False
        start_x = xs[0]
        for r, x in zip(mrows, xs):
            if r["mode"] == 1 and not in_span:
                in_span, start_x = True, x
            elif r["mode"] != 1 and in_span:
                axes[1].axvspan(start_x, x, color="tab:red", alpha=0.2)
                in_span = False
        axes[1].set_title("Pong GAR1 s_fast and Surprise-mode samples (logged metrics_steps.jsonl)")
        axes[1].set_xlabel("Post-warm-up live raw frames")
        axes[1].set_ylabel("s_fast")
        axes[1].legend()

    def eval_returns(run_dir: Path) -> list[float]:
        p = run_dir / "eval_checkpoints.csv"
        if not p.exists():
            return []
        with p.open() as f:
            return [float(r["greedy_return"]) for r in csv.DictReader(f)]

    rg = eval_returns(run_dir_g)
    rm = eval_returns(run_dir_m)
    xpos = [0, 1]
    axes[2].scatter(np.full(len(rg), 0) + np.linspace(-0.08, 0.08, max(len(rg), 1)), rg, color="tab:blue", label=f"GAR1 (n={len(rg)} eval episodes)")
    axes[2].scatter(np.full(len(rm), 1) + np.linspace(-0.08, 0.08, max(len(rm), 1)), rm, color="tab:orange", label=f"MFEC (n={len(rm)} eval episodes)")
    axes[2].hlines(np.mean(rg), -0.2, 0.2, color="tab:blue", lw=3) if rg else None
    axes[2].hlines(np.mean(rm), 0.8, 1.2, color="tab:orange", lw=3) if rm else None
    axes[2].set_xticks(xpos, ["GAR1", "MFEC"])
    axes[2].set_ylabel("Greedy episode return (points)")
    axes[2].set_title("Smoke greedy evaluation at end of 5,000 post-warm-up decisions (1 seed — NOT Phase C result)")
    axes[2].legend()

    fig.tight_layout()
    fig.savefig(reports / "phase_a_smoke.png", dpi=120)
    print("Saved reports/phase_a_smoke.png and reports/tables/phase_a_smoke_summary.csv")


if __name__ == "__main__":
    main()
