"""Offline analysis & figures for the Phase B Pong diagnosis.

Reads ONLY saved diagnostic JSON/NPZ artifacts and an existing smoke checkpoint.
Never touches test seeds, never runs environment rollouts, never modifies gar/core.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results" / "pong_diagnostics"
OUT_DIR = REPO_ROOT / "docs" / "experiments" / "phase-b" / "diagnosis"

PAIRS = [("default", 101, 4181), ("default", 102, 5745), ("g3", 101, 4181)]


def load_stream(prefix: str, kind: str, seed: int):
    base = f"{prefix}_{kind}_s{seed}_seed{seed}"
    m = json.loads((RESULTS_DIR / f"{base}.json").read_text())
    z = np.load(RESULTS_DIR / f"{base}.npz")
    cols = [str(c) for c in z["cols"]]
    arr = z["arr"]
    return m, {k: arr[:, i] for i, k in enumerate(cols)}


def rolling_mean(x: np.ndarray, w: int) -> np.ndarray:
    if len(x) < w:
        return np.convolve(x, np.ones(w) / w, mode="valid")
    c = np.concatenate([[0.0], np.cumsum(x, dtype=np.float64)])
    return (c[w:] - c[:-w]) / w


def time_since_point(r: np.ndarray, max_bin: int = 200) -> np.ndarray:
    out = np.empty(len(r), dtype=np.int64)
    last = -max_bin
    for t in range(len(r)):
        if r[t] != 0:
            last = t
        out[t] = min(max_bin, t - last)
    return out


def ud_self_better(cols: dict[str, np.ndarray], mask: np.ndarray) -> float:
    """On steps where the executed action a_t is UP(2) or DOWN(3), fraction of steps where
    pre-update W assigns lower squared prediction error to the EXECUTED action's predicted
    z_next than to the OPPOSITE vertical action's predicted z_next.
    Uses counterfactual esq_a2/esq_a3 computed every step BEFORE model update.
    """
    a = cols["a_t"][mask].astype(int)
    e2, e3 = cols["esq_a2"][mask], cols["esq_a3"][mask]
    self_e = np.where(a == 2, e2, e3)
    swap_e = np.where(a == 2, e3, e2)
    return float((self_e < swap_e).mean())


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary: dict = {"fixed_action_baselines": [], "streams": {}, "counterfactual_ud": {}, "serve_vs_rally": {}}

    fixed = json.loads((RESULTS_DIR / "fixed_action_baselines.json").read_text())
    summary["fixed_action_baselines"] = fixed

    streams = {}
    for prefix, seed, i0 in PAIRS:
        for kind in ("stat", "aba"):
            m, c = load_stream(prefix, kind, seed)
            streams[(prefix, kind, seed)] = (m, c)
            key = f"{prefix}_{kind}_s{seed}"
            summary["streams"][key] = {
                "steps_done": m["steps_done"],
                "perm_changes_verified": len(m["perm_change_log"]),
                "lens_hash_unchanged": m["lens_hash_unchanged"],
                "surprise_openings_total": m["surprise_openings_total"],
                "surprise_mode_pct_full": float(100.0 * (c["mode"] == 1).mean()),
                "stationary_window_openings": m.get("window_pre_4k", {}).get("surprise_openings"),
                "mean_train_ep_return": m["mean_train_ep_return"],
                "mean_train_ep_len": m["mean_train_ep_len"],
                "greedy_end_permA_mean": m["greedy_end_permA_mean"],
                "greedy_end_permB_mean": m["greedy_end_permB_mean"],
                "greedy_end_permA_rets": m["greedy_end_permA_rets"],
                "greedy_end_permB_rets": m["greedy_end_permB_rets"],
                "win_pre_4k": m["window_pre_4k"],
                "win_post_4k5": m["window_post_4500"],
            }

    # 1) Serve-pause vs active-rally decomposition on stationary streams (default seeds 101, 102).
    bins = [("0-10", 1, 10), ("10-25", 11, 25), ("25-40", 26, 40), ("40-70", 41, 70), ("70+", 71, 200)]
    rally_agg = {k: {"esq": [], "sfast": [], "modes": []} for k, _, _ in bins}
    for seed in (101, 102):
        _, c = streams[("default", "stat", seed)]
        dt = time_since_point(c["r_t"])
        for k, lo, hi in bins:
            m = (dt >= lo) & (dt <= hi)
            rally_agg[k]["esq"].append(c["e_sq_online"][m])
            rally_agg[k]["sfast"].append(c["s_fast"][m])
            rally_agg[k]["modes"].append(c["mode"][m])
    summary["serve_vs_rally"] = {}
    for k, _, _ in bins:
        esq = np.concatenate(rally_agg[k]["esq"])
        sf = np.concatenate(rally_agg[k]["sfast"])
        md = np.concatenate(rally_agg[k]["modes"])
        summary["serve_vs_rally"][k] = {
            "n_steps": int(len(esq)),
            "step_share_pct": round(100.0 * len(esq) / sum(v["n_steps"] for v in summary["serve_vs_rally"].values()) if summary["serve_vs_rally"] else 0.0, 2),
            "esq_mean": round(float(esq.mean()), 4),
            "esq_p50": round(float(np.median(esq)), 4),
            "esq_p95": round(float(np.percentile(esq, 95)), 4),
            "sfast_mean": round(float(sf.mean()), 4),
            "sfast_gt_open_frac_pct": round(100.0 * float((sf > 2.5).mean()), 2),
            "mode_surprise_pct": round(100.0 * float((md == 1).mean()), 2),
        }
    tot_n = sum(v["n_steps"] for v in summary["serve_vs_rally"].values())
    for v in summary["serve_vs_rally"].values():
        v["step_share_pct"] = round(100.0 * v["n_steps"] / tot_n, 2)

    # 2) Counterfactual UP/DOWN action consequence tracking (clean esq_a2 vs esq_a3 on executed UD steps).
    summary["counterfactual_ud"] = {}
    for (prefix, kind, seed), (m, c) in streams.items():
        i0 = PAIRS[0][2] if seed == 101 else PAIRS[1][2]
        t1_idx = (m["t1_total_dec"] - 2000) if m["t1_total_dec"] is not None else (m["ref_t1_total_dec"] - 2000)
        ranges = [("pre_4000", (t1_idx - 4000, t1_idx)),
                  ("post_0_250", (t1_idx, t1_idx + 250)),
                  ("post_250_1000", (t1_idx + 250, t1_idx + 1000)),
                  ("post_1000_4500", (t1_idx + 1000, t1_idx + 4500))]
        rec = {}
        for name, (lo, hi) in ranges:
            mask = np.zeros(len(c["a_t"]), dtype=bool)
            mask[max(0, lo):min(len(mask), hi)] = True
            ud_mask = mask & np.isin(c["a_t"], [2, 3])
            a = c["a_t"][mask].astype(int)
            es = c["esq_a0"][mask]
            for ai in (1, 2, 3):
                es = np.minimum(es, c[f"esq_a{ai}"][mask])
            rec[name] = {
                "self_better_than_vertical_swap_on_UD_pct": round(100.0 * ud_self_better(c, ud_mask), 2),
                "n_UD": int(ud_mask.sum()),
                "argmin_counterfactual_matches_executed_pct": round(100.0 * float((np.stack([c[f"esq_a{ai}"][mask] for ai in range(4)], axis=1).argmin(axis=1) == a).mean()), 2),
                "esq_online_mean": round(float(c["e_sq_online"][mask].mean()), 4),
                "s_fast_mean": round(float(c["s_fast"][mask].mean()), 4),
            }
        summary["counterfactual_ud"][f"{prefix}_{kind}_s{seed}"] = rec

    # 3) Confidence gating selectivity on default stationary pre-window.
    conf_sel = {}
    for seed in (101, 102):
        m, c = streams[("default", "stat", seed)]
        s = slice(0, 4000)
        sf, cm, cr = c["s_fast"][s], c["conf_mem"][s], c["conf_rb"][s]
        above = sf > 2.5
        conf_sel[f"seed_{seed}"] = {
            "conf_rb_mean": round(float(cr.mean()), 4),
            "conf_rb_gt_0p5_pct": round(100.0 * float((cr > 0.5).mean()), 2),
            "conf_mem_mean": round(float(cm.mean()), 4),
            "conf_max_gt_0p5_pct": round(100.0 * float((np.maximum(cm, cr) > 0.5).mean()), 2),
            "sfast_above_open_pct": round(100.0 * float(above.mean()), 2),
            "sfast_above_open_AND_confident_pct": round(100.0 * float((above & (np.maximum(cm, cr) > 0.5)).mean()), 2),
            "frac_of_sfast_alarms_that_pass_conf_gate_pct": round(100.0 * float((above & (np.maximum(cm, cr) > 0.5)).sum() / max(1, above.sum())), 2),
        }
    summary["confidence_gate_selectivity"] = conf_sel

    # ---------------- Figures ----------------
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "figure.dpi": 130})

    # FIG D1: false surprise on stationary streams
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    ax = axes[0]
    labels, means, meds, p95s = [], [], [], []
    for k in summary["serve_vs_rally"]:
        v = summary["serve_vs_rally"][k]
        labels.append(f"{k}\n({v['step_share_pct']:.0f}% of steps)")
        means.append(v["esq_mean"]); meds.append(v["esq_p50"]); p95s.append(v["esq_p95"])
    x = np.arange(len(labels))
    w = 0.27
    ax.bar(x - w, means, width=w, label="mean e_sq", color="#4C78A8")
    ax.bar(x, meds, width=w, label="median e_sq", color="#72B7B2")
    ax.bar(x + w, p95s, width=w, label="p95 e_sq", color="#F58518")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_yscale("log")
    ax.set_ylabel("squared prediction error e_sq (log scale)")
    ax.set_title("Stationary Pong: prediction error by steps since last point\n(40+ steps = longer rallies; 0-40 = serve & early flight)")
    ax.legend(fontsize=7.5)

    ax2 = axes[1]
    ms = [summary["serve_vs_rally"][k]["mode_surprise_pct"] for k in summary["serve_vs_rally"]]
    above_s = [summary["serve_vs_rally"][k]["sfast_gt_open_frac_pct"] for k in summary["serve_vs_rally"]]
    ax2.bar(x - 0.18, ms, width=0.36, label="% steps in Surprise mode", color="#E45756")
    ax2.bar(x + 0.18, above_s, width=0.36, label="% steps with s_fast > 2.5", color="#B279A2")
    ax2.set_xticks(x); ax2.set_xticklabels(labels, fontsize=7.5)
    ax2.set_ylabel("percent of steps (%)")
    ax2.set_title("False surprise on UNCHANGED physics comes from rare rallies")
    ax2.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_d1_serve_vs_rally_false_surprise.png")
    plt.close(fig)

    # FIG D2: counterfactual action consequence error around true switch vs clock-matched stationary
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.8), sharex=True)
    colors = {"default": ("#4C78A8", "#E45756"), "g3": ("#59A14F", "#F28E2B")}
    for row, seed in enumerate((101, 102)):
        ax_top, ax_bot = axes[row]
        for prefix in ("default",) if seed == 102 else ("default", "g3"):
            for kind in ("stat", "aba"):
                m, c = streams[(prefix, kind, seed)]
                t1_idx = (m["t1_total_dec"] - 2000) if m["t1_total_dec"] is not None else (m["ref_t1_total_dec"] - 2000)
                sl = slice(t1_idx - 300, t1_idx + 4500)
                xs = np.arange(-300, 4500)
                # 250-step bins for self-better-UD and s_fast
                bx, bs, bu = [], [], []
                for b0 in range(-250, 4500, 250):
                    lo, hi = t1_idx + b0, t1_idx + b0 + 250
                    mask = np.zeros(len(c["a_t"]), dtype=bool)
                    mask[max(0, lo):min(len(mask), hi)] = True
                    udm = mask & np.isin(c["a_t"], [2, 3])
                    bx.append(b0 + 125)
                    bs.append(float(c["s_fast"][mask].mean()))
                    bu.append(100.0 * ud_self_better(c, udm) if udm.sum() > 0 else np.nan)
                col = colors[prefix][0] if kind == "stat" else colors[prefix][1]
                ls = "-" if kind == "stat" else "--"
                lbl = f"{prefix} {'stationary' if kind=='stat' else 'A→B swap at t1'}"
                ax_top.plot(bx, bs, ls=ls, color=col, lw=1.6, label=lbl)
                ax_bot.plot(bx, bu, ls=ls, color=col, lw=1.6, label=lbl)
        for ax in (ax_top, ax_bot):
            ax.axvline(0, color="black", lw=1.2)
            ax.text(70, 3.42, "t1 switch (scorer-only,\nnever given to agent)", fontsize=6.5, color="black", va="top")
            ax.grid(alpha=0.25)
        ax_top.axhline(2.5, color="gray", ls=":", lw=1, label="open_thresh=2.5")
        ax_top.set_ylabel("mean s_fast (250-step bins)")
        ax_top.set_ylim(0, 3.6)
        ax_top.set_title(f"Seed {seed}: s_fast (surprise meter)")
        ax_top.legend(fontsize=6.5, ncol=2, loc="upper right")
        ax_bot.axhline(50, color="gray", ls=":", lw=1, label="50% (coin-flip)")
        ax_bot.set_ylim(0, 100)
        ax_bot.set_ylabel("UP/DOWN direction accuracy (%)")
        ax_bot.set_xlabel("Decision steps relative to Switch 1 t1 (post-warm-up)")
        ax_bot.set_title(f"Seed {seed}: Predicts UP vs DOWN correctly?")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_d2_switch_sfast_vs_action_consequence.png")
    plt.close(fig)

    # FIG D3: performance near floor vs fixed-action baselines
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    ax = axes[0]
    labels_b, vals_b, cols_b = [], [], []
    for b in fixed:
        if b["seed"] == 101:
            labels_b.append(str(b["policy"]))
            vals_b.append(21.0 + b["mean_episode_return"])
            cols_b.append("#9E9E9E")
    for prefix, seed, lab in [("default", 101, "def s101\nstat (gr A)"), ("default", 101, "def s101\nA→B (gr B)"),
                              ("default", 102, "def s102\nstat (gr A)"), ("default", 102, "def s102\nA→B (gr B)"),
                              ("g3", 101, "g3 s101\nstat (gr A)"), ("g3", 101, "g3 s101\nA→B (gr B)")]:
        kind = "stat" if "stat" in lab else "aba"
        m, _ = streams[(prefix, kind, seed)]
        labels_b.append(lab)
        vals_b.append(21.0 + (m["greedy_end_permA_mean"] if kind == "stat" else m["greedy_end_permB_mean"]))
        cols_b.append("#4C78A8" if prefix == "default" else "#F28E2B")
    xb = np.arange(len(labels_b))
    ax.bar(xb, vals_b, color=cols_b)
    ax.axhline(0, color="black", lw=1)
    ax.set_xticks(xb); ax.set_xticklabels(labels_b, fontsize=6.8, rotation=40, ha="right")
    ax.set_ylabel("Agent points scored per game (0 = loses 0-21)")
    ax.set_title("End-of-run greedy points scored per game (n=3 episodes each)\n21 = opponent's score in every game")
    ax.set_ylim(-0.05, 1.4)

    ax2 = axes[1]
    lbl2, vals2, cols2 = [], [], []
    for prefix, seed in [("default", 101), ("default", 102), ("g3", 101)]:
        for kind in ("stat", "aba"):
            m, c = streams[(prefix, kind, seed)]
            lbl2.append(f"{prefix}\n{kind}\ns{seed}")
            vals2.append(float(100.0 * (c["mode"] == 1).mean()))
            cols2.append("#4C78A8" if prefix == "default" else "#F28E2B")
    ax2.bar(np.arange(len(lbl2)), vals2, color=cols2)
    ax2.set_xticks(np.arange(len(lbl2))); ax2.set_xticklabels(lbl2, fontsize=7.5)
    ax2.set_ylabel("% of all live post-warm-up decisions in Surprise mode")
    ax2.set_title("Time spent in Surprise mode (default open=2.5 vs g3 open=9.51)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_d3_performance_floor_and_surprise_time.png")
    plt.close(fig)

    (OUT_DIR / "analysis_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps({
        "serve_vs_rally": summary["serve_vs_rally"],
        "counterfactual_ud": summary["counterfactual_ud"],
        "confidence_gate_selectivity": summary["confidence_gate_selectivity"],
        "stream_totals": {k: {"surprise_openings": v["surprise_openings_total"], "mode_pct": round(v["surprise_mode_pct_full"], 2),
                              "train_ret": round(v["mean_train_ep_return"], 2), "ep_len": round(v["mean_train_ep_len"], 1),
                              "greedyA": v["greedy_end_permA_mean"], "greedyB": v["greedy_end_permB_mean"]}
                          for k, v in summary["streams"].items()},
        "fixed_baselines": fixed,
    }, indent=2, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
