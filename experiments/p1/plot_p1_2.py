"""Generate P1.2 result plots strictly from saved test-results JSON and scatter npz."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
RES_JSON = REPO_ROOT / "docs" / "research" / "tables" / "p1_2_test_results.json"
SCATTER_NPZ = REPO_ROOT / "results" / "p1" / "p1_2_scatter_samples.npz"
FIG_DIR = REPO_ROOT / "docs" / "research" / "figures"

ORDER = ["A_16", "B_f", "C_2x2", "C_4x4_disjoint", "C_8x8", "A_32"]
COLORS = {
    "A_16": "#6b7280",
    "B_f": "#d97706",
    "C_2x2": "#60a5fa",
    "C_4x4_disjoint": "#2563eb",
    "C_8x8": "#7c3aed",
    "A_32": "#059669",
}
LABELS = {
    "A_16": "A_16 (d=256)",
    "B_f": "B_f stock 4x4 (d=256)",
    "C_2x2": "C_2x2 (d=64)",
    "C_4x4_disjoint": "C_4x4_disjoint (d=256)",
    "C_8x8": "C_8x8 (d=1024)",
    "A_32": "A_32 (d=1024)",
}


def main() -> None:
    import json
    res = json.loads(RES_JSON.read_text())
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # Figure 1: Position MAE bars with 95% CIs for linear and rff_512 on the 3 primary targets
    targets = [("ball_x", "Ball x (in-play)"), ("ball_y", "Ball y (in-play)"), ("our_paddle_y", "Our paddle y (all frames)")]
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.2), sharey=True)
    x = np.arange(len(targets))
    w = 0.13
    for ax, pk, title in zip(axes, ("linear", "rff_512"), ("Linear ridge probe (primary)", "Nonlinear RFF ridge probe H=512 (co-primary)")):
        for i, m in enumerate(ORDER):
            means = [res["methods"][m][pk]["targets"][t]["mae"] for t, _ in targets]
            lo = [m_v - res["methods"][m][pk]["targets"][t]["mae_ci95"][0] for m_v, (t, _) in zip(means, targets)]
            hi = [res["methods"][m][pk]["targets"][t]["mae_ci95"][1] - m_v for m_v, (t, _) in zip(means, targets)]
            ax.bar(x + (i - 2.5) * w, means, w, yerr=[lo, hi], capsize=2.5, label=LABELS[m], color=COLORS[m], alpha=0.92)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in targets])
        ax.set_title(title, fontsize=12)
        ax.set_ylabel("Held-out test MAE (64x64 px, lower is better)")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8.5, loc="upper right")
        ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
    fig.suptitle(f"P1.2 — Position MAE on held-out Test (error bars: 95% episode-cluster bootstrap CIs over {res['dataset_episode_counts']['test']} episodes)\n"
                 f"Pre-registered H2 verdict: {res['h2_verdict']['verdict']}", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "p1_2_position_mae.png", dpi=135)
    plt.close(fig)

    # Figure 2: Forest plot of paired MAE difference vs B_f (negative = better than B_f)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8), sharex=True)
    comp_methods = ["C_4x4_disjoint", "C_2x2", "C_8x8"]
    for ax, pk in zip(axes, ("linear", "rff_512")):
        y_pos = np.arange(len(comp_methods) * 3)[::-1]
        labels_y = []
        for i, m in enumerate(comp_methods):
            for j, (t, short) in enumerate(zip(("ball_x", "ball_y", "our_paddle_y"), ("ball_x", "ball_y", "our_paddle"))):
                key = f"{m}_minus_B_f"
                d = res["paired_comparisons"][pk][key][t]
                y = y_pos[i * 3 + j]
                color = COLORS[m]
                ax.errorbar(d["mean_diff"], y, xerr=[[d["mean_diff"] - d["ci95_low"]], [d["ci95_high"] - d["mean_diff"]]], fmt="o", color=color, capsize=4, markersize=6)
                labels_y.append(f"{m} − {short}")
        ax.axvline(0.0, color="black", lw=1.2, label="No change vs B_f (0)")
        ax.axvline(-2.0, color="green", ls="--", lw=1, label="−2.0 px improvement")
        ax.axvline(2.0, color="red", ls="--", lw=1, label="+2.0 px worsening margin τ_pos")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels_y, fontsize=8.5)
        ax.set_xlabel("Paired MAE difference (method − B_f) in px; negative = better than B_f")
        ax.set_title(f"{pk} probe: paired difference vs B_f (95% CI)")
        ax.grid(axis="x", alpha=0.25)
        ax.legend(fontsize=8, loc="lower right")
    fig.suptitle("P1.2 — Paired error change relative to stock B_f (episode-cluster bootstrap over whole test episodes)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "p1_2_paired_vs_bf.png", dpi=135)
    plt.close(fig)

    # Figure 3: Mean primary MAE by dimension and method + online latency
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    xx_m = np.arange(len(ORDER))
    m_lin = [res["methods"][m]["linear"]["mean_primary_3pos_mae_ep_mean"] for m in ORDER]
    m_rff = [res["methods"][m]["rff_512"]["mean_primary_3pos_mae_ep_mean"] for m in ORDER]
    ax1.bar(xx_m - 0.18, m_lin, 0.36, label="linear ridge", color="#0284c7")
    ax1.bar(xx_m + 0.18, m_rff, 0.36, label="RFF-512 ridge", color="#9333ea")
    for i, (vl, vr) in enumerate(zip(m_lin, m_rff)):
        ax1.text(i - 0.18, vl + 0.12, f"{vl:.2f}", ha="center", va="bottom", fontsize=8)
        ax1.text(i + 0.18, vr + 0.12, f"{vr:.2f}", ha="center", va="bottom", fontsize=8)
    ax1.set_xticks(xx_m)
    ax1.set_xticklabels([f"{m}\n(d={res['methods_dim'][m]})" for m in ORDER], fontsize=8.5)
    ax1.set_ylabel("Mean MAE of 3 primary position targets (px, lower is better)")
    ax1.set_ylim(0, max(m_lin + m_rff) * 1.22)
    ax1.set_title("Spatial layout effect on mean primary position error")
    ax1.legend(fontsize=9)
    ax1.grid(axis="y", alpha=0.3)

    med = [res["latency_and_cost_train_only"][m]["process_median_ms"] for m in ORDER]
    p95 = [res["latency_and_cost_train_only"][m]["process_p95_ms"] for m in ORDER]
    xx = np.arange(len(ORDER))
    ax2.bar(xx - 0.18, med, 0.36, label="median ms", color="#0284c7")
    ax2.bar(xx + 0.18, p95, 0.36, label="p95 ms", color="#ea580c")
    ax2.set_xticks(xx)
    ax2.set_xticklabels(ORDER, rotation=25, ha="right", fontsize=9)
    ax2.set_ylabel("Sequential online process() time (ms)")
    ax2.set_title("Perception latency on Train frames")
    ax2.legend(fontsize=9)
    ax2.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "p1_2_dimension_latency.png", dpi=135)
    plt.close(fig)

    # Figure 4: ball_x scatter parity (B_f vs C_4x4_disjoint vs C_8x8 vs A_16) linear probe
    if SCATTER_NPZ.is_file():
        sc = np.load(SCATTER_NPZ)
        fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))
        for ax, m in zip(axes, ["B_f", "C_4x4_disjoint", "C_8x8", "A_16"]):
            key_t = f"{m}__linear__ball_x__true"
            if key_t not in sc.files:
                continue
            tr = sc[key_t]
            pr = sc[f"{m}__linear__ball_x__pred"]
            if len(tr) > 6000:
                idx = np.linspace(0, len(tr) - 1, 6000).astype(int)
                tr, pr = tr[idx], pr[idx]
            ax.scatter(tr, pr, s=4, alpha=0.18, color=COLORS[m])
            ax.plot([0, 64], [0, 64], "k--", lw=1)
            mae = res["methods"][m]["linear"]["targets"]["ball_x"]["mae"]
            r2 = res["methods"][m]["linear"]["targets"]["ball_x"]["r2"]
            ax.set_title(f"{m} linear (d={res['methods_dim'][m]})\nMAE={mae:.2f} px, R²={r2:.3f}", fontsize=11)
            ax.set_xlabel("True ball x (px)")
            ax.set_xlim(0, 64); ax.set_ylim(0, 64)
            ax.set_aspect("equal")
        axes[0].set_ylabel("Predicted ball x (px)")
        fig.suptitle("P1.2 — Predicted vs true ball x on held-out Test (linear ridge probe)", fontsize=13)
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        fig.savefig(FIG_DIR / "p1_2_scatter_ballx.png", dpi=130)
        plt.close(fig)

    print("Wrote P1.2 figures to", FIG_DIR)


if __name__ == "__main__":
    main()
