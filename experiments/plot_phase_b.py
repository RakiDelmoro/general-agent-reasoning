"""Build Phase B plots and small summary CSVs from logged calibration files ONLY."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", default="results/phase_b_calibration")
    p.add_argument("--out-dir", default="docs/experiments/phase-b")
    args = p.parse_args()

    res_dir = Path(args.results_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = json.loads((res_dir / "calibration_summary.json").read_text())

    # ---------------- CSV 1: Stage 1 distributions ----------------
    s1_rows = []
    for s_str, m in summary["stage1_stationary"].items():
        row = {"seed": int(s_str), "steps_done": m["steps_done"], "raw_frames_live": m["raw_frames_live"]}
        row["surprise_time_pct"] = m["surprise_time_pct"]
        row["surprise_openings"] = m["surprise_openings"]
        row["mean_train_episode_return"] = m["mean_train_episode_return"]
        for metric in ("s_t", "s_fast", "d1", "lev"):
            for q in ("mean", "std", "p50", "p90", "p95", "p99", "p99_5", "max"):
                row[f"{metric}_{q}"] = round(float(m[metric][q]), 6)
        s1_rows.append(row)
    # Add median-across-seeds row
    med_row = {"seed": "median", "steps_done": int(np.median([r["steps_done"] for r in s1_rows])),
               "raw_frames_live": int(np.median([r["raw_frames_live"] for r in s1_rows])),
               "surprise_time_pct": float(np.median([r["surprise_time_pct"] for r in s1_rows])),
               "surprise_openings": float(np.median([r["surprise_openings"] for r in s1_rows])),
               "mean_train_episode_return": float(np.median([r["mean_train_episode_return"] for r in s1_rows if r["mean_train_episode_return"] is not None]))}
    for metric in ("s_t", "s_fast", "d1", "lev"):
        for q in ("mean", "std", "p50", "p90", "p95", "p99", "p99_5", "max"):
            k = f"{metric}_{q}"
            med_row[k] = round(float(np.median([r[k] for r in s1_rows])), 6)
    s1_rows.append(med_row)
    fields = list(s1_rows[0].keys())
    with open(out_dir / "stage1_distributions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(s1_rows)

    # ---------------- CSV 2: Stage 2 screen ----------------
    screen = summary["stage2_screen"]
    grid = summary["grid"]
    with open(out_dir / "stage2_screen.csv", "w", newline="", encoding="utf-8") as f:
        fields2 = ["grid_index", "open_thresh", "close_thresh", "tau_close", "surprise_time_pct",
                   "surprise_openings", "steps_done", "below_2pct"]
        w = csv.DictWriter(f, fieldnames=fields2)
        w.writeheader()
        for s in screen:
            g = grid[int(s["grid_index"])]
            w.writerow({
                "grid_index": int(s["grid_index"]),
                "open_thresh": g["open_thresh"], "close_thresh": g["close_thresh"],
                "tau_close": g["tau_close"], "surprise_time_pct": s["surprise_time_pct"],
                "surprise_openings": s["surprise_openings"], "steps_done": s["steps_done"],
                "below_2pct": int(float(s["surprise_time_pct"]) < 2.0),
            })

    # ---------------- CSV 3: Stage 3 paired details ----------------
    with open(out_dir / "stage3_paired_recovery.csv", "w", newline="", encoding="utf-8") as f:
        cols = ["grid_index", "slot", "seed", "complete_pair", "pre_permA_on", "pre_permB_on",
                "post_permB_on", "post_permA_on", "pre_permB_off", "post_permB_off", "post_permA_off",
                "b_gain_on", "b_gain_off", "paired_b_gain_delta", "post_step_reward_on", "post_step_reward_off"]
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for d in summary["stage3_pair_details"]:
            w.writerow(d)

    # ---------------- Figure 1: stationary s_fast distribution ----------------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    bins = np.linspace(0.0, max(8.0, float(summary["formula_inputs"]["s_fast_p99_5_median"]) * 1.4), 120)
    for s_str in summary["stage1_stationary"]:
        npz_p = res_dir / f"stage1_stationary_default_seed{s_str}_series.npz"
        with np.load(npz_p) as z:
            sf = z["s_fast"]
        axes[0].hist(sf, bins=bins, density=True, histtype="step", lw=1.4, label=f"seed {s_str}")
    axes[0].axvline(2.5, color="crimson", ls="--", lw=1.3, label="default open=2.5")
    axes[0].axvline(1.4, color="orange", ls="--", lw=1.3, label="default close=1.4")
    axes[0].set_yscale("log")
    axes[0].set_title("Stationary Pong s_fast (default config, validation seeds)")
    axes[0].set_xlabel("s_fast (validation only)")
    axes[0].set_ylabel("Density (log scale)")
    axes[0].legend(fontsize=8)

    labels = [f"g{i}\no={grid[i]['open_thresh']:.2f}\nc={grid[i]['close_thresh']:.2f}\nt={grid[i]['tau_close']:.4g}"
              for i in range(len(grid))]
    s_pct = [s["surprise_time_pct"] for s in screen]
    colors = ["#2b8cbe" if v < 2.0 else "#d95f0e" for v in s_pct]
    axes[1].bar(range(len(s_pct)), s_pct, color=colors)
    axes[1].axhline(2.0, color="black", ls="--", lw=1.4, label="2% false-alarm budget")
    axes[1].set_xticks(range(len(s_pct)))
    axes[1].set_xticklabels(labels, fontsize=7)
    axes[1].set_ylabel("Stationary Surprise time (%)")
    axes[1].set_title("Stage 2 stationary screen (seed 101, 4k dec)")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_stationary_and_stage2.png", dpi=130)
    plt.close(fig)

    # ---------------- Figure 2: s_fast around Switch 1 ----------------
    selected_indices = summary["selected_grid_indices"]
    seeds_present = sorted({int(d["seed"]) for d in summary["stage3_pair_details"]})
    slot_labels = {int(c["slot"]): f"slot {c['slot']} (g{c['grid_index']})" for c in summary["candidates_meta"]}
    fig, axes = plt.subplots(1, max(1, len(selected_indices)), figsize=(6.2 * max(1, len(selected_indices)), 4.4), squeeze=False)
    for col, gidx in enumerate(selected_indices):
        ax = axes[0][col]
        # ON slot runs only
        slot = next(c["slot"] for c in summary["candidates_meta"] if c["grid_index"] == gidx)
        plotted = 0
        for seed in seeds_present:
            cand_rows = sorted((res_dir / "runs").glob(f"stage3_slot{slot}_on_grid{gidx}_seed{seed}.json"))
            for jp in cand_rows:
                data = json.loads(jp.read_text())
                pts = data.get("s_fast_window_t1", [])
                if not pts:
                    continue
                # bin into 25-decision bins for readable mean trace
                rel = np.array([p["rel_dec"] for p in pts], dtype=float)
                sf = np.array([p["s_fast"] for p in pts], dtype=float)
                centers, means = [], []
                for b0 in range(-500, 500, 25):
                    m = (rel >= b0) & (rel < b0 + 25)
                    if m.any():
                        centers.append(b0 + 12.5)
                        means.append(float(sf[m].mean()))
                ax.plot(centers, means, alpha=0.75, lw=1.3, label=f"seed {seed}")
                plotted += 1
        g = grid[gidx]
        ax.axvline(0.0, color="crimson", ls="--", lw=1.5, label="Switch 1 t1 (scorer-only, never given to agent)")
        ax.axhline(g["open_thresh"], color="orange", ls=":", lw=1.3, label=f"open={g['open_thresh']}")
        ax.axhline(g["close_thresh"], color="green", ls=":", lw=1.3, label=f"close={g['close_thresh']}")
        ax.set_title(f"{slot_labels.get(slot, f'grid {gidx}')} s_fast around Switch 1 ({plotted} runs)")
        ax.set_xlabel("Decisions relative to Switch 1 t1 (negative = regime A, positive = regime B)")
        ax.set_ylabel("s_fast (25-decision bin mean)")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_sfast_around_switch1.png", dpi=130)
    plt.close(fig)

    # ---------------- Figure 3: A -> B paired recovery ON vs OFF ----------------
    cands_meta = summary["candidates_meta"]
    fig, axes = plt.subplots(1, len(cands_meta), figsize=(6.4 * max(1, len(cands_meta)), 4.5), squeeze=False)
    for col, cm in enumerate(cands_meta):
        ax = axes[0][col]
        slot = int(cm["slot"])
        gidx = int(cm["grid_index"])
        # Collect complete pairs across seeds
        pre_on, post_on_b, post_off_b, post_on_a, post_off_a = [], [], [], [], []
        for d in summary["stage3_pair_details"]:
            if int(d["grid_index"]) != gidx:
                continue
            if d.get("b_gain_on") is not None:
                pre_on.append(float(d["pre_permB_on"]))
                post_on_b.append(float(d["post_permB_on"]))
                post_on_a.append(float(d["post_permA_on"]))
            if d.get("b_gain_off") is not None:
                post_off_b.append(float(d["post_permB_off"]))
                post_off_a.append(float(d["post_permA_off"]))
        # Group means over complete pairs where both exist (use paired subset)
        paired_d = [d for d in summary["stage3_pair_details"] if int(d["grid_index"]) == gidx and d.get("complete_pair")]
        if paired_d:
            cats = ["Pre A->B\n(on permB)", "Pre A->B\n(on permA)", "Post ON\n(on permB)", "Post OFF twin\n(on permB)",
                    "Post ON\n(on permA)", "Post OFF twin\n(on permA)"]
            vals = [
                np.mean([d["pre_permB_on"] for d in paired_d]),
                np.mean([d["pre_permA_on"] for d in paired_d]),
                np.mean([d["post_permB_on"] for d in paired_d]),
                np.mean([d["post_permB_off"] for d in paired_d]),
                np.mean([d["post_permA_on"] for d in paired_d]),
                np.mean([d["post_permA_off"] for d in paired_d]),
            ]
            errs = [
                np.std([d["pre_permB_on"] for d in paired_d]),
                np.std([d["pre_permA_on"] for d in paired_d]),
                np.std([d["post_permB_on"] for d in paired_d]),
                np.std([d["post_permB_off"] for d in paired_d]),
                np.std([d["post_permA_on"] for d in paired_d]),
                np.std([d["post_permA_off"] for d in paired_d]),
            ]
            bar_colors = ["#999999", "#999999", "#2b8cbe", "#e34a33", "#9ecae1", "#fcae91"]
            x = np.arange(len(cats))
            ax.bar(x, vals, yerr=errs, capsize=4, color=bar_colors)
            ax.set_xticks(x)
            ax.set_xticklabels(cats, fontsize=7)
        ax.set_ylim(-22.5, 0.5)
        ax.set_ylabel("Greedy episode return (mean ± std over complete pairs)")
        ax.set_title(
            f"Grid g{gidx}: Surprise ON vs OFF twin (n_pairs={cm['n_paired_seeds']})\n"
            f"Stage2 stat Surprise={cm['stage2_surprise_pct']:.2f}%, mean paired B-gain delta={cm['mean_paired_delta']}"
        )
    fig.tight_layout()
    fig.savefig(out_dir / "fig3_stage3_recovery.png", dpi=130)
    plt.close(fig)
    print(f"Wrote Phase B plots and CSVs to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
