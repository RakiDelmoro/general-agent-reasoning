"""Render P1.2 Markdown result tables programmatically from p1_2_test_results.json.

Writes docs/research/tables/P1_2_TABLES.md and prints a compact console summary.
"""
from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
RES_JSON = REPO_ROOT / "docs" / "research" / "tables" / "p1_2_test_results.json"
OUT_MD = REPO_ROOT / "docs" / "research" / "tables" / "P1_2_TABLES.md"
RESULTS_MD = REPO_ROOT / "docs" / "research" / "P1_RESULTS.md"
BEGIN_MARK = "<!-- BEGIN P1_2_TABLES -->"
END_MARK = "<!-- END P1_2_TABLES -->"

METHOD_ORDER = ["A_16", "A_32", "B_f", "C_2x2", "C_4x4_disjoint", "C_8x8"]
PROBE_ORDER = ["linear", "rff_512", "rff_128", "knn_cos"]
PRIMARY_TARGETS = ["ball_x", "ball_y", "our_paddle_y"]


def main() -> None:
    res = json.loads(RES_JSON.read_text())
    dims = res["methods_dim"]
    lines: list[str] = []

    v = res["h2_verdict"]
    lines.append("### Pre-registered H2 verdict (from frozen gates and paired bootstrap)")
    lines.append("")
    lines.append(f"- **Overall H2 verdict: `{v['verdict']}`** (computed verbatim by `compute_h2_verdict` per protocol addendum).")
    lines.append(f"- Per-primary-probe `C_4x4_disjoint` vs `B_f` (H2a) labels: `linear` = `{v['c4_labels_by_probe']['linear']}`, `rff_512` = `{v['c4_labels_by_probe']['rff_512']}`.")
    lines.append(f"- Validation-only best C variant (pre-frozen selection for P1.3 reference): `{v['best_c_variant_on_validation']}`.")
    lines.append(f"- P1.1 baseline reproducibility check: `{res['p1_1_baseline_identity_check']['status']}` (max absolute MAE drift vs P1.1: `{res['p1_1_baseline_identity_check'].get('max_abs_mae_drift_vs_p1_1', 'n/a')}`).")
    lines.append(f"- Frozen commit evaluated: `{res['frozen_gates']['head_commit']}` (origin/main at test time: `{res['frozen_gates']['origin_main_commit']}`; frozen config SHA-256 `{res['frozen_config_sha256'][:16]}…`).")
    lines.append(f"- Test evaluation wall time: `{res['elapsed_test_eval_seconds']:.2f} s`.")
    lines.append("")

    for pk in PROBE_ORDER:
        title_pk = {
            "linear": "Linear ridge (primary)",
            "rff_512": "Nonlinear RFF-512 ridge (co-primary)",
            "rff_128": "Nonlinear RFF-128 ridge (capacity sensitivity)",
            "knn_cos": "Cosine k-NN (secondary non-backprop probe, never overrides H2)",
        }[pk]
        lines.append(f"#### Probe `{pk}` — {title_pk}")
        lines.append("")
        header = "| Method | Dim | ball_x MAE [95% CI] | ball_y MAE [95% CI] | our_paddle MAE [95% CI] | cpu_paddle MAE [95% CI] | sep_y MAE | sep_y rel.err | Mean 3-pos MAE (macro-ep) [95% CI] | ball_present acc |"
        sep = "|---|---:|---|---|---|---|---|---:|---|---|"
        lines.extend([header, sep])
        for m in METHOD_ORDER:
            t = res["methods"][m][pk]["targets"]
            bp = t["ball_present"]
            m3 = res["methods"][m][pk]
            hp = t["ball_x"].get("head_param_count")
            hp_str = f"{hp}" if hp is not None else "non-param (k-NN)"
            row = (
                f"| `{m}` | {dims[m]} | "
                f"{t['ball_x']['mae']:.3f} [{t['ball_x']['mae_ci95'][0]:.2f}, {t['ball_x']['mae_ci95'][1]:.2f}] | "
                f"{t['ball_y']['mae']:.3f} [{t['ball_y']['mae_ci95'][0]:.2f}, {t['ball_y']['mae_ci95'][1]:.2f}] | "
                f"{t['our_paddle_y']['mae']:.3f} [{t['our_paddle_y']['mae_ci95'][0]:.2f}, {t['our_paddle_y']['mae_ci95'][1]:.2f}] | "
                f"{t['cpu_paddle_y']['mae']:.3f} [{t['cpu_paddle_y']['mae_ci95'][0]:.2f}, {t['cpu_paddle_y']['mae_ci95'][1]:.2f}] | "
                f"{t['separation_y']['mae']:.3f} | {t['separation_y']['relative_sep_error']:.3f} | "
                f"{m3['mean_primary_3pos_mae_ep_mean']:.3f} [{m3['mean_primary_3pos_mae_ci95'][0]:.2f}, {m3['mean_primary_3pos_mae_ci95'][1]:.2f}] | "
                f"{bp['accuracy']:.3f} |"
            )
            lines.append(row)
        lines.append("")

    # R² and NRMSE table for primary probes
    lines.append("#### R² and normalized RMSE (NRMSE = RMSE / train-target-std) on primary targets")
    lines.append("")
    lines.append("| Method | Linear R² (bx / by / paddle) | Linear NRMSE (bx / by / paddle) | RFF-512 R² (bx / by / paddle) | kNN R² (bx / by / paddle) |")
    lines.append("|---|---|---|---|---|")
    for m in METHOD_ORDER:
        cells = []
        for pk in ("linear", "rff_512"):
            t = res["methods"][m][pk]["targets"]
            cells.append("/".join(f"{t[x]['r2']:.3f}" for x in PRIMARY_TARGETS))
        t_l = res["methods"][m]["linear"]["targets"]
        nrmse = "/".join(f"{t_l[x]['nrmse_train_std']:.3f}" for x in PRIMARY_TARGETS)
        t_k = res["methods"][m]["knn_cos"]["targets"]
        r2k = "/".join(f"{t_k[x]['r2']:.3f}" for x in PRIMARY_TARGETS)
        lines.append(f"| `{m}` | {cells[0]} | {nrmse} | {cells[1]} | {r2k} |")
    lines.append("")

    # Paired comparisons vs B_f and vs A_32
    lines.append("#### Paired MAE differences (method − reference, 64×64 px; negative = method better; 95% episode-cluster bootstrap CI)")
    lines.append("")
    pairs = [("C_4x4_disjoint", "B_f"), ("C_8x8", "A_32"), ("C_8x8", "B_f"), ("C_2x2", "B_f"), ("C_4x4_disjoint", "A_16")]
    lines.append("| Probe | Contrast | ball_x Δ [95% CI] | ball_y Δ [95% CI] | our_paddle Δ [95% CI] | Mean-3 Δ [95% CI] |")
    lines.append("|---|---|---|---|---|---|")
    for pk in PROBE_ORDER:
        for m1, m2 in pairs:
            pc = res["paired_comparisons"][pk][f"{m1}_minus_{m2}"]
            def fmt(t):
                d = pc[t]
                return f"{d['mean_diff']:+.3f} [{d['ci95_low']:+.2f}, {d['ci95_high']:+.2f}]"
            lines.append(f"| `{pk}` | `{m1}` − `{m2}` | {fmt('ball_x')} | {fmt('ball_y')} | {fmt('our_paddle_y')} | {fmt('__mean_primary__')} |")
    lines.append("")

    # Selected hyperparameters and head parameter counts
    lines.append("#### Validation-selected hyperparameters and head parameter counts (Train/Validation only)")
    lines.append("")
    lines.append("| Method | linear λ_rel (bx / by / paddle) | RFF-512 λ_rel (bx / by / paddle) | linear head params (bx/by/paddle) | RFF-512 head params (bx/by/paddle) | kNN k (selected on Val) |")
    lines.append("|---|---|---|---|---|---:|")
    frozen = json.loads((REPO_ROOT / "docs" / "research" / "P1_2_FROZEN_CONFIG.json").read_text())
    vm = frozen["validation_metrics"]
    for m in METHOD_ORDER:
        ll = "/".join(f"{vm[m]['linear'][t]['selected_lambda_rel']}" for t in PRIMARY_TARGETS)
        rl = "/".join(f"{vm[m]['rff_512'][t]['selected_lambda_rel']}" for t in PRIMARY_TARGETS)
        lp = "/".join(str(vm[m]["linear"][t]["head_param_count"]) for t in PRIMARY_TARGETS)
        rp = "/".join(str(vm[m]["rff_512"][t]["head_param_count"]) for t in PRIMARY_TARGETS)
        kk = vm[m]["knn_cos"]["ball_x"]["selected_k"]
        lines.append(f"| `{m}` | {ll} | {rl} | {lp} | {rp} | {kk} |")
    lines.append("")

    # Latency and bytes
    lines.append("#### Dimensionality, memory per state, and online latency (measured on Train)")
    lines.append("")
    lines.append("| Method | State dim | Bytes/state (float32) | Median ms/frame | p95 ms/frame | Mean throughput (states/s) |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for m in METHOD_ORDER:
        lat = res["latency_and_cost_train_only"][m]
        lines.append(f"| `{m}` | {lat['state_dim']} | {lat['bytes_per_state_float32']:,} | {lat['process_median_ms']:.3f} | {lat['process_p95_ms']:.3f} | {lat['process_throughput_states_per_sec']:.0f} |")
    lines.append("")

    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    text_block = "\n".join(lines)
    OUT_MD.write_text(text_block, encoding="utf-8")
    if RESULTS_MD.is_file() and BEGIN_MARK in RESULTS_MD.read_text(encoding="utf-8"):
        src = RESULTS_MD.read_text(encoding="utf-8")
        pre, rest = src.split(BEGIN_MARK, 1)
        _, post = rest.split(END_MARK, 1)
        RESULTS_MD.write_text(pre + BEGIN_MARK + "\n\n" + text_block + "\n\n" + END_MARK + post, encoding="utf-8")
        print(f"Embedded P1.2 tables into {RESULTS_MD}")
    print(f"Wrote {OUT_MD}")
    print("H2 verdict:", v["verdict"], "labels:", v["c4_labels_by_probe"])


if __name__ == "__main__":
    main()
