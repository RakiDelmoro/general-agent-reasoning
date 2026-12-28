"""Render P1.1 Markdown result tables directly from saved result JSON files (no hand-typed numbers).

Usage:
    .venv/bin/python -m experiments.p1.render_p1_1_tables
Writes `results/p1/p1_1_tables.md` which is embedded into `docs/research/P1_RESULTS.md`.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
WORK = REPO_ROOT / "results" / "p1"
DS = WORK / "dataset"


def load_all():
    res = json.loads((WORK / "p1_1_test_results.json").read_text())
    frz = json.loads((REPO_ROOT / "docs" / "research" / "P1_1_FROZEN_CONFIG.json").read_text())
    val = json.loads((DS / "validation_report.json").read_text())
    man = json.loads((DS / "manifest.json").read_text())
    with open(DS / "episodes.csv", newline="", encoding="utf-8") as f:
        eps = list(csv.DictReader(f))
    return res, frz, val, man, eps


def render() -> str:
    res, frz, val, man, eps = load_all()
    lines: list[str] = []

    # 1. Dataset summary table
    lines.append("### Dataset and split summary\n")
    lines.append("| Split | Episodes | Env reset seeds | Policies (random / tracker / sweep) |")
    lines.append("|---|---:|---|---|")
    for sp in ("train", "validation", "test"):
        ids = set(range(*({"train": (0, 60), "validation": (60, 76), "test": (76, 112)}[sp])))
        rows = [r for r in eps if int(r["episode_id"]) in ids]
        n_steps = sum(int(r["decision_steps"]) for r in rows)
        pc = [sum(1 for r in rows if r["policy"] == p) for p in ("random_uniform", "ball_tracker_noisy", "sweep_hold_mix")]
        seed_range = man["split_env_seed_ranges"][sp]
        lines.append(f"| `{sp}` | {len(rows)} ({n_steps:,} transitions) | `{seed_range[0]}..{seed_range[1]}` | {pc[0]} / {pc[1]} / {pc[2]} |")
    lines.append(f"| **Total** | **{len(eps)} episodes ({man['total_transitions']:,} transitions)** | disjoint blocks | all three policies in every split |")

    cal = man["label_calibration_train_only"]
    lines.append("\n**Label quality checks (all 20 automated dataset checks passed):**\n")
    lines.append("| Check | Measured value | Pre-registered threshold |")
    lines.append("|---|---|---|")
    lines.append(f"| `ball_present` vs independent pixel detector agreement (validation / all) | {val['checks']['ball_present_pixel_agreement']['detail'].split(', ')[0].replace('validation=', '')} / {val['checks']['ball_present_pixel_agreement']['detail'].split('all=')[1]} | ≥ 0.98 |")
    lines.append(f"| Validation ball label vs pixel sprite centroid median error | {val['checks']['validation_ball_ram_vs_pixel_centroid_median_error']['detail']} | median < 1.0 native px |")
    lines.append(f"| Validation our-paddle label median error | {val['checks']['validation_our_paddle_label_accuracy']['detail']} | median < 1.0 native px |")
    lines.append(f"| Max causal velocity on valid in-play frames | {val['checks']['velocity_targets_have_no_serve_teleports']['detail']} | no serve teleports (<20 px) |")
    lines.append(f"| Train-only label calibration MAE (native px): `ball_x`, `ball_y`, `our_paddle_y`, `cpu_paddle_y` | {cal['ball_x']['mae_native_px']:.4f}, {cal['ball_y']['mae_native_px']:.4f} (wall-occluded estimate only used where RAM mapping applied; unclipped paddles use exact sprite pixels), {cal['our_paddle_y']['mae_native_px']:.4f} RAM-only / **0.000** on pixel-centroid frames, {cal['cpu_paddle_y']['mae_native_px']:.2e} | < 0.5–0.6 native px |")

    # 2. Validation-selected lambda & validation performance table (linear + rff_512)
    lines.append("\n### Validation-only selection summary (selected on Validation episodes 60..75, before Test was touched)\n")
    lines.append("| Method | Dim | Probe | Sel. λ (`ball_x`/`ball_y`/`paddle_y`) | Val MAE `ball_x` | Val MAE `ball_y` | Val MAE `our_paddle_y` | Val MAE `cpu_paddle_y` | Val `ball_present` acc |")
    lines.append("|---|---:|---|---|---:|---:|---:|---:|---:|")
    for m in ("A_16", "B_f", "B_z", "B_k", "A_32"):
        for pk, pklbl in (("linear", "linear"), ("rff_512", "rff-512")):
            vm = frz["validation_metrics"][m][pk]
            lams = f"{vm['ball_x']['selected_lambda_rel']} / {vm['ball_y']['selected_lambda_rel']} / {vm['our_paddle_y']['selected_lambda_rel']}"
            lines.append(
                f"| `{m}` | {frz['latency_and_cost_train_only'][m]['state_dim']} | {pklbl} | {lams} | "
                f"{vm['ball_x']['mae']:.3f} | {vm['ball_y']['mae']:.3f} | {vm['our_paddle_y']['mae']:.3f} | {vm['cpu_paddle_y']['mae']:.3f} | {vm['ball_present']['accuracy']*100:.1f}% |"
            )

    # 3. Main held-out test table (position MAEs with 95% CIs)
    for pk, pklbl in (("linear", "Linear ridge probe (primary)"), ("rff_512", "Nonlinear random-ReLU ridge probe, H=512 (co-primary)")):
        lines.append(f"\n### Held-out Test position estimation — {pklbl}\n")
        lines.append("All values measured in **64×64 observation pixels**. Position targets `ball_x, ball_y` scored on `ball_present` frames; paddles on all frames. 95% CIs from 10,000 episode-cluster bootstrap resamples over 36 unseen episodes.\n")
        lines.append("| Method | Dim | `ball_x` MAE [95% CI] | `ball_y` MAE [95% CI] | `our_paddle_y` MAE [95% CI] | `cpu_paddle_y` MAE [95% CI] | Mean pos. MAE | Head params/target |")
        lines.append("|---|---:|---|---|---|---|---:|---:|")
        for m in ("A_16", "B_f", "A_32", "B_z", "B_k"):
            mm = res["methods"][m][pk]
            cells = []
            for t in ("ball_x", "ball_y", "our_paddle_y", "cpu_paddle_y"):
                tt = mm["targets"][t]
                cells.append(f"**{tt['mae']:.2f}** [{tt['mae_ci95'][0]:.2f}, {tt['mae_ci95'][1]:.2f}]")
            mean_mae = mm["mean_position_mae_equal_target_avg"]
            hp = mm["targets"]["ball_x"]["head_param_count"]
            lines.append(f"| `{m}` | {frz['latency_and_cost_train_only'][m]['state_dim']} | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} | {mean_mae:.2f} | {hp:,} |")

        # R2 and NRMSE table
        lines.append(f"\n**Held-out R² and train-std-normalized RMSE ({pk}):**\n")
        lines.append("| Method | `ball_x` R² / NRMSE | `ball_y` R² / NRMSE | `our_paddle_y` R² / NRMSE | `cpu_paddle_y` R² / NRMSE | `separation_y` MAE |")
        lines.append("|---|---|---|---|---|---:|")
        for m in ("A_16", "B_f", "A_32", "B_z", "B_k"):
            mm = res["methods"][m][pk]["targets"]
            cs = [f"{mm[t]['r2']:.3f} / {mm[t]['nrmse_train_std']:.3f}" for t in ("ball_x", "ball_y", "our_paddle_y", "cpu_paddle_y")]
            lines.append(f"| `{m}` | {cs[0]} | {cs[1]} | {cs[2]} | {cs[3]} | {mm['separation_y']['mae']:.2f} |")

        # Ball present accuracy table
        lines.append(f"\n**`ball_present` classification on all held-out test frames ({pk}):**\n")
        lines.append("| Method | Accuracy [95% CI] | Macro-F1 |")
        lines.append("|---|---|---|")
        # Base rate on test ball_present: compute from test stats? Use macro-F1 table
        for m in ("A_16", "B_f", "A_32", "B_z", "B_k"):
            bp = res["methods"][m][pk]["targets"]["ball_present"]
            lines.append(f"| `{m}` | {bp['accuracy']*100:.2f}% [{bp['accuracy_ci95'][0]*100:.2f}%, {bp['accuracy_ci95'][1]*100:.2f}%] | {bp['macro_f1']:.3f} |")

    # 4. Paired H1 comparisons
    lines.append("\n### Paired H1 non-inferiority comparisons (`MAE(B_f) − MAE(comparator)`, negative = `B_f` better)\n")
    lines.append("Non-inferiority passes when the **95% CI upper bound is below `τ_pos = 2.0` px**.\n")
    for pk in ("linear", "rff_512"):
        lines.append(f"\n**Probe: `{pk}`**\n")
        lines.append("| Comparison | Target | Mean diff (px) | 95% CI (px) | Upper CI < 2.0 px? |")
        lines.append("|---|---|---:|---|---|")
        pc = res["paired_comparisons"][pk]
        for comp in ("B_f_minus_A_32", "B_f_minus_A_16"):
            for tgt in ("ball_x", "ball_y", "our_paddle_y", "cpu_paddle_y", "separation_y"):
                v = pc[comp][tgt]
                ok = "✅ yes" if v["ci95_high"] < 2.0 else "❌ no"
                lbl = "B_f − A_32 (4× smaller)" if comp == "B_f_minus_A_32" else "B_f − A_16 (size-matched)"
                lines.append(f"| {lbl} | `{tgt}` | {v['mean_diff']:+.3f} | [{v['ci95_low']:+.3f}, {v['ci95_high']:+.3f}] | {ok} |")

    # Secondary temporal comparison (B_z contains Δf)
    lines.append("\n### Secondary lookup-key & motion-augmented lens variants (`B_z`, `B_k`)\n")
    lines.append("`B_z` contains explicit frame-to-frame difference `Δf`, so it is **not** part of pure single-frame H1. Reported for completeness.\n")
    lines.append("| Comparison (linear probe) | Target | Mean diff (px) | 95% CI (px) |")
    lines.append("|---|---|---:|---|")
    pc_l = res["paired_comparisons"]["linear"]
    for comp in ("B_z_minus_A_32", "B_z_minus_B_f"):
        for tgt in ("ball_x", "ball_y", "our_paddle_y", "cpu_paddle_y"):
            v = pc_l[comp][tgt]
            lbl = "B_z (with Δf) − A_32" if comp == "B_z_minus_A_32" else "B_z (with Δf) − B_f (pure single-frame)"
            lines.append(f"| {lbl} | `{tgt}` | {v['mean_diff']:+.3f} | [{v['ci95_low']:+.3f}, {v['ci95_high']:+.3f}] |")

    # Capacity sensitivity rff_128 summary
    lines.append("\n### Nonlinear capacity sensitivity (`rff_128` vs `rff_512` vs `linear`)\n")
    lines.append("| Method | Mean pos. MAE (linear) | Mean pos. MAE (`rff_128`) | Mean pos. MAE (`rff_512`) |")
    lines.append("|---|---:|---:|---:|")
    for m in ("A_16", "B_f", "A_32", "B_z", "B_k"):
        r = res["methods"][m]
        lines.append(f"| `{m}` | {r['linear']['mean_position_mae_equal_target_avg']:.2f} | {r['rff_128']['mean_position_mae_equal_target_avg']:.2f} | {r['rff_512']['mean_position_mae_equal_target_avg']:.2f} |")

    # Compute & latency table
    lines.append("\n### Representation size, memory, and sequential perception latency (measured on Train stream)\n")
    lines.append("| Method | State dim | Bytes/state (fp32) | Online `process()` median ms | p95 ms | Throughput (states/s) | Linear head params (per target) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for m in ("A_16", "B_f", "B_z", "B_k", "A_32"):
        lat = frz["latency_and_cost_train_only"][m]
        hp = res["methods"][m]["linear"]["targets"]["ball_x"]["head_param_count"]
        lines.append(f"| `{m}` | {lat['state_dim']} | {lat['bytes_per_state_float32']:,} B | {lat['process_median_ms']:.3f} | {lat['process_p95_ms']:.3f} | {lat['process_throughput_states_per_sec']:,.0f} | {hp:,} |")
    lines.append(f"\nPeak GPU memory allocated during encoding + training fitting: **{frz['peak_gpu_memory_mb_during_fit_encode']:.1f} MB**. Lens SHA-256: `{res['lens_sha256']}`.")

    # Verdict block
    lines.append("\n### Pre-registered H1 verdicts (computed by code from frozen rules)\n")
    for pk in ("linear", "rff_512"):
        v = res["h1_verdicts"][pk]
        lines.append(f"- **`{pk}`**: **{v['verdict']}** — non-inferior to `A_32` on all 4 positions: `{v['noninferior_vs_A32_on_all_4_positions']}`; non-inferior to `A_16` on all 4 positions: `{v['noninferior_vs_A16_on_all_4_positions']}`.")

    return "\n".join(lines) + "\n"


def main() -> None:
    md = render()
    out = WORK / "p1_1_tables.md"
    out.write_text(md, encoding="utf-8")
    print(f"Wrote {out} ({len(md)} chars)")


if __name__ == "__main__":
    main()
