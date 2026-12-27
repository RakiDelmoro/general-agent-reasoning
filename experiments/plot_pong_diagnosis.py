"""Render Pong diagnosis figures and CSV tables from logged diagnostic files ONLY."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def rolling_mean(x: np.ndarray, w: int = 50) -> np.ndarray:
    if len(x) < w:
        return x.copy()
    c = np.concatenate([[0.0], np.cumsum(x)])
    y = (c[w:] - c[:-w]) / w
    pad_l = (w - 1) // 2
    pad_r = w - 1 - pad_l
    return np.pad(y, (pad_l, pad_r), mode="edge")[:len(x)]


def main() -> int:
    res = Path("results/pong_diagnostics")
    out = Path("docs/experiments/pong-diagnosis")
    out.mkdir(parents=True, exist_ok=True)
    summary = json.loads((res / "diagnostics_summary.json").read_text())

    # CSV 1: fixed-action baselines
    fa = summary["fixed_action_baselines"]
    with open(out / "fixed_action_baselines.csv", "w", newline="", encoding="utf-8") as f:
        fields = list(fa[0].keys())
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(fa)

    # CSV 2: window summary across streams
    win_rows = []
    metrics = [
        "beta_mean", "surprise_mode_pct", "frac_sfast_above_open", "frac_sfast_above_open_AND_confident",
        "max_consec_steps_sfast_above_open", "motion_share_of_error_energy", "action_identifiability_all",
        "action_identifiability_ud_only", "log_esq_self_over_esq_swapped_ud_mean",
        "frac_self_better_than_swapped_ud", "q_rb_spread_mean_p50", "q_mem_spread_mean_p50",
        "q_blend_spread_mean_p50", "covered_cnt_mean", "train_mean_step_reward",
    ]
    for s in summary["probe_streams"]:
        for wname, wkey in (("pre_4k", "window_pre_4k"), ("post_4.5k", "window_post_4500")):
            wd = s[wkey]
            row = {
                "tag": s["tag"], "seed": s["seed"], "schedule": s["schedule"],
                "open_thresh": s["open_thresh"], "window": wname, "n_steps": wd["n_steps"],
                "s_fast_mean": wd["s_fast_mean_p50_p90"][0], "s_fast_p50": wd["s_fast_mean_p50_p90"][1],
                "s_fast_p90": wd["s_fast_mean_p50_p90"][2],
                "e_sq_online_mean": wd["e_sq_mean_p50"][0], "e_sq_frozenW_mean": wd["e_sq_frozenW_mean_p50"][0],
                "noise2_mean": wd["noise2_post_mean"],
                "act0_frac": wd["action_frac"]["0"], "act1_frac": wd["action_frac"]["1"],
                "act2_frac": wd["action_frac"]["2"], "act3_frac": wd["action_frac"]["3"],
            }
            for m in metrics:
                v = wd.get(m)
                row[m] = (round(float(v[0]), 5) if isinstance(v, list) else (round(float(v), 5) if v is not None else None))
            win_rows.append(row)
    with open(out / "window_summary.csv", "w", newline="", encoding="utf-8") as f:
        fields = list(win_rows[0].keys())
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(win_rows)

    # Load series for default streams
    def load_series(tag: str, seed: int):
        with np.load(res / f"{tag}_seed{seed}.npz") as z:
            arr = z["arr"]
            cols = [str(c) for c in z["cols"]]
        return arr, {c: i for i, c in enumerate(cols)}

    # Figure 1: fixed-action vs GAR1 mean episode returns
    fig, ax = plt.subplots(figsize=(9, 4))
    labels_order = ["NOOP_0", "FIRE_1", "UP_2", "DOWN_3", "RANDOM_UNIFORM"]
    x_labels = [p.replace("_", " ") for p in labels_order]
    for si, seed in enumerate((101, 102)):
        vals = []
        for p in labels_order:
            r = next(r for r in fa if r["seed"] == seed and r["policy"] == p)
            vals.append(r["mean_episode_return"])
        x = np.arange(len(x_labels)) + (si - 0.5) * 0.36
        ax.bar(x, vals, width=0.34, label=f"Fixed policy (seed {seed})")
    # Overlay GAR1 probe train means for default streams as dashed horizontal reference per seed
    for seed, color in ((101, "navy"), (102, "darkgreen")):
        g = next((s for s in summary["probe_streams"] if s["tag"] == f"default_stat_s{seed}"), None)
        if g:
            ax.axhline(g["mean_train_ep_return"], color=color, ls="--", lw=1.2, label=f"GAR1 online train mean (seed {seed}): {g['mean_train_ep_return']:.2f}")
    ax.set_xticks(np.arange(len(x_labels)))
    ax.set_xticklabels(x_labels)
    ax.set_ylabel("Mean episode return (points, negative)")
    ax.set_ylim(min(-23.0, ax.get_ylim()[0]), 0.5)
    ax.set_title("Pong episode return on validation seeds: constant-action references vs default GAR-1")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig1_fixed_action_references.png", dpi=130)
    plt.close(fig)

    # Figure 2: matched stationary vs ABA s_fast, online vs frozen-W e_sq, noise2 (seeds 101, 102)
    fig, axes = plt.subplots(3, 2, figsize=(13, 10), squeeze=False)
    for col, seed in enumerate((101, 102)):
        st_tag = next((s["tag"] for s in summary["probe_streams"] if s["tag"] == f"default_stat_s{seed}"), None)
        ab_tag = next((s["tag"] for s in summary["probe_streams"] if s["tag"] == f"default_aba_s{seed}"), None)
        if not (st_tag and ab_tag):
            continue
        st_arr, st_i = load_series(st_tag, seed)
        ab_arr, ab_i = load_series(ab_tag, seed)
        s_info = next(s for s in summary["probe_streams"] if s["tag"] == ab_tag)
        sw = int(s_info["switch_post_warm_idx"])
        rel_grid = np.arange(-1500, 2500, 25)
        for label, arr, idx_map, color in (("Stationary (matched indices)", st_arr, st_i, "gray"),
                                           ("A -> B (UP/DOWN swap)", ab_arr, ab_i, "crimson")):
            r_axis = np.arange(len(arr)) - sw
            centers, sf_m, esq_on, esq_fw, n2 = [], [], [], [], []
            for c in rel_grid:
                m = (r_axis >= c - 12.5) & (r_axis < c + 12.5)
                if m.any():
                    centers.append(c)
                    sf_m.append(np.mean(arr[m, idx_map["s_fast"]]))
                    esq_on.append(np.mean(arr[m, idx_map["e_sq_online"]]))
                    esq_fw.append(np.mean(arr[m, idx_map["e_sq_frozenW"]]))
                    n2.append(np.mean(arr[m, idx_map["noise2_post"]]))
            c = np.array(centers)
            axes[0][col].plot(c, sf_m, color=color, lw=1.3, label=label)
            axes[1][col].plot(c, esq_on, color=color, lw=1.1, ls="-", label=f"{label} online e_sq")
            axes[1][col].plot(c, esq_fw, color=color, lw=1.1, ls="--", alpha=0.8, label=f"{label} frozen-W(t1) e_sq")
            axes[2][col].plot(c, n2, color=color, lw=1.3, label=label)
        for row_i in range(3):
            ax = axes[row_i][col]
            ax.axvline(0, color="black", ls="--", lw=1.2)
            ax.legend(fontsize=7, loc="upper left")
            ax.set_xlabel("Decisions relative to Switch 1 t1 (scorer-only switch time)")
        axes[0][col].axhline(2.5, color="orange", ls=":", lw=1, label="default open=2.5")
        axes[0][col].legend(fontsize=7, loc="upper left")
        axes[0][col].set_ylabel("s_fast (25-dec mean)")
        axes[0][col].set_title(f"Seed {seed}: s_fast matched stationary vs A->B")
        axes[1][col].set_ylabel("Mean squared z error (log scale)")
        axes[1][col].set_yscale("log")
        axes[1][col].set_title(f"Seed {seed}: online RLS error vs frozen-W(t1) counterfactual")
        axes[2][col].set_ylabel("noise2 EMA (post-update)")
        axes[2][col].set_title(f"Seed {seed}: referee noise2 normalization")
    fig.tight_layout()
    fig.savefig(out / "fig2_matched_error_noise2.png", dpi=130)
    plt.close(fig)

    # Figure 3: UP/DOWN action-swap log error ratio around switch (default config, seeds 101, 102)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), squeeze=False)
    for col, seed in enumerate((101, 102)):
        st_tag = f"default_stat_s{seed}"
        ab_tag = f"default_aba_s{seed}"
        if not (res / f"{st_tag}.json").exists() or not (res / f"{ab_tag}.json").exists():
            continue
        st_arr, st_i = load_series(st_tag, seed)
        ab_arr, ab_i = load_series(ab_tag, seed)
        sw = int(next(s for s in summary["probe_streams"] if s["tag"] == ab_tag)["switch_post_warm_idx"])
        for label, arr, im, color in (("Stationary", st_arr, st_i, "gray"), ("A -> B swap", ab_arr, ab_i, "crimson")):
            a_t = arr[:, im["a_t"]].astype(int)
            esq = np.stack([arr[:, im[f"esq_a{k}"]] for k in range(4)], axis=1)
            swp = np.array([0, 1, 3, 2])[a_t]
            ratio = np.log((esq[np.arange(len(a_t)), a_t] + 1e-12) / (esq[np.arange(len(a_t)), swp] + 1e-12))
            # Mask to UP/DOWN actions by interpolating over non-UD positions for a continuous rolling estimate
            ud = (a_t == 2) | (a_t == 3)
            xs = np.arange(len(arr))
            r_ud = np.interp(xs, xs[ud], ratio[ud])
            sm = rolling_mean(r_ud, 51)
            r_axis = xs - sw
            m = (r_axis >= -1200) & (r_axis <= 2000)
            axes[0][col].plot(r_axis[m], sm[m], color=color, lw=1.4, label=label)
        axes[0][col].axhline(0.0, color="black", lw=1.0)
        axes[0][col].axvline(0.0, color="black", ls="--", lw=1.2)
        axes[0][col].set_title(f"Seed {seed}: log[e_sq(self a_t) / e_sq(swapped action)] on UP/DOWN (51-step mean)")
        axes[0][col].set_xlabel("Decisions relative to Switch 1")
        axes[0][col].set_ylabel("Log error ratio (<0: model thinks self-action fits better)")
        axes[0][col].legend(fontsize=8)
    # Right second panel slot? Simplify: replace axes layout with 1x2 single figure and use axes[1][0] unused -> recreate clean 1x2
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for col, seed in enumerate((101, 102)):
        st_tag, ab_tag = f"default_stat_s{seed}", f"default_aba_s{seed}"
        if not (res / f"{st_tag}.json").exists() or not (res / f"{ab_tag}.json").exists():
            continue
        st_arr, st_i = load_series(st_tag, seed)
        ab_arr, ab_i = load_series(ab_tag, seed)
        sw = int(next(s for s in summary["probe_streams"] if s["tag"] == ab_tag)["switch_post_warm_idx"])
        for label, arr, im, color in (("Stationary", st_arr, st_i, "gray"), ("A -> B swap", ab_arr, ab_i, "crimson")):
            a_t = arr[:, im["a_t"]].astype(int)
            esq = np.stack([arr[:, im[f"esq_a{k}"]] for k in range(4)], axis=1)
            swp = np.array([0, 1, 3, 2])[a_t]
            ratio = np.log((esq[np.arange(len(a_t)), a_t] + 1e-12) / (esq[np.arange(len(a_t)), swp] + 1e-12))
            ud = (a_t == 2) | (a_t == 3)
            xs = np.arange(len(arr))
            r_ud = np.interp(xs, xs[ud], ratio[ud])
            sm = rolling_mean(r_ud, 51)
            r_axis = xs - sw
            m = (r_axis >= -1200) & (r_axis <= 2000)
            axes[col].plot(r_axis[m], sm[m], color=color, lw=1.4, label=label)
        axes[col].axhline(0.0, color="black", lw=1.0)
        axes[col].axvline(0.0, color="black", ls="--", lw=1.2)
        axes[col].set_title(f"Seed {seed}: log[e_sq(self) / e_sq(swapped)] (51-step mean, UP/DOWN steps)")
        axes[col].set_xlabel("Decisions relative to Switch 1 (scorer-only switch)")
        axes[col].set_ylabel("Log error ratio (<0: self-action fits better)")
        axes[col].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig3_action_swap_ratio.png", dpi=130)
    plt.close(fig)

    print("Wrote Pong diagnosis plots and CSVs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
