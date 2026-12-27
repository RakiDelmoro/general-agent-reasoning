# Experiments Registry

This directory records phase experiments in order. Each completed phase gate gets its own self-contained folder containing `report.md` plus only small plots and summary CSVs derived from real logs in `results/`. Raw logs, checkpoints (`.pt`), and shared warm-up arrays (`.npz`) stay in git-ignored `results/`.

## Status and evidence summary

| Phase | Protocol / Config | Git commit | Seeds | Budgets (post-warm-up live frames) | Status | Report & results |
|---|---|---|---|---|---|---|
| **A** — Scaffold, workers, unit tests, smoke | `protocol_gar1_pixels_v1.md`, `gar1_default.yaml` (`sha256:23604cee…`) | tests+smoke tree committed as `c67e4aaf`; report `0639b88` (moved into `docs/` later) | `0` (smoke only) | 5,000 live decisions (~20k raw frames on skip 4, 5k on Maze) | **Complete — gate passed; stopped before B** | [phase-a/report.md](phase-a/report.md) |
| **B** — Validation calibration & freeze | pre-declared in `phase-b/pre_declaration.md` (commit `2b2b3b8`); writes `gar1_v1_frozen.yaml` (`sha256:8353b4c5…`) | calibration on `2b2b3b8`; report committed after run | Validation **only** `[101, 102, 103]` (zero test-seed runs) | 55.57 min compute (cap 56 min); ≤8 pre-declared configs; Stage 1 15k dec/seed, Stage 2 4k dec seed 101, Stage 3 9,181–10,745 dec/run | **Complete — stopped at gate; H2 substantive validation NEGATIVE despite mechanical label `SUPPORTED` (n=2 pairs, floor tie-noise; see report box)** | [phase-b/report.md](phase-b/report.md) |
| **B follow-up** — Pong mechanism diagnosis (pre-test-seed) | n/a (default GAR-1 & frozen config untouched) | diagnosis scripts on pre-launch commits | Validation **only** `[101, 102]` | ~35k–41k post-warm-up raw frames per stream; 6 streams + fixed-action references | **Complete — root causes of false surprise and non-selective switch signal identified; awaiting researcher choice on Phase C entry (Options A/B/C)** | [phase-b/diagnosis_report.md](phase-b/diagnosis_report.md) |
| **C (H1 stationary)** — Pong core comparisons on stationary | `gar1_v1_frozen.yaml` (`sha256:8353b4c582b0…`, frozen unchanged) | `gar/core`+config identical across run commits `039c8de2`, `5075624e`, `84f942f8`; `git_dirty_at_start=false` | Test `[0,1,2]` (`n_seeds=3` all 4 core arms) | `[25k, 50k, 100k, 250k]` post-warm-up raw frames | **Complete — H1 FALSIFIED, kill rule TRIGGERED** (GAR-1 `-21.00` on all seeds at 100k/250k; MFEC `-18.07`/`-18.07`); seeds `[3,4]` not run | [phase-c/h1_stationary_report.md](phase-c/h1_stationary_report.md) + [MFEC finding & proposals](../proposals/mfec_findings_and_future_research.md) |
| **C (complete core report)** — Pong stationary + A→B→A core cells | `gar1_v1_frozen.yaml` (`sha256:8353b4c582b0…`, frozen unchanged) | `gar/core`+config unchanged across run commits; all `git_dirty_at_start=false` | Test `[0,1,2]` stationary (`n_seeds=3`; `no_surprise_no_consol` stationary `n=1`); Test `[0,1]` `aba_switch` (`n_seeds=2`) | `[25k, 50k, 100k, 250k]` post-warm-up raw frames | **Complete — stopped at Phase C gate.** H1 Falsified; H2 Not Supported (Surprise time low at 0.09–0.13% on ABA, but no post-switch greedy benefit over NoSurprise). Phases D/E & optional ablations remain blocked; P0/P1 diagnostics proposed awaiting approval. | [phase-c/phase_c_pong_results.md](phase-c/phase_c_pong_results.md) |
| **C (H2 A→B→A)** — Surprise ON vs OFF on UP↔DOWN swaps | `gar1_v1_frozen.yaml` (`sha256:8353b4c582b0…`) | focus cutover pre-declared in `phase-c/focus_addendum.md` | Test `[0,1]` (`n_seeds=2`) | `[25k, 50k, 100k, 250k]` post-warm-up raw frames | **Complete — H2 Not Supported** (`GAR1_frozen` vs `no_surprise_no_consol` overlap at -21/-20 point floor; Surprise time 0.09–0.13%; thresholds not tuned on test seeds) | [phase-c/phase_c_pong_results.md](phase-c/phase_c_pong_results.md) |
| **D** — Maze ablations, H3, H4, noisy-TV guard | frozen config + one-factor switches | n/a | n/a | n/a | **Blocked by H1 kill rule** (not started; requires researcher approval after diagnosis) | `phase-d/` (not created) |
| **E** — Mario stress test & live dashboard (H5) | `gar1_mario_frozen.yaml` hashed before test runs | n/a | n/a | n/a | **Blocked by H1 kill rule** (not started; requires researcher approval after diagnosis) | `phase-e/` (not created) |

## Phase A headline numbers (engineering readiness, not H1–H5)

- **Tests:** 27 passed, 0 failed, 0 skipped (227.05 s) — all Mario tests included.
- **Pong throughput:** 81.57 live decisions/s (326.26 raw frames/s) with planning off and default learning + tidy on.
- **Peak tensor VRAM:** 266.8–559.0 MiB across arms; Scrapbook sizes 619–6,779 notes (cap 20,000); lens frozen hashes unchanged and bit-identical across Pong GAR1/MFEC.
- **Smoke greedy returns (not hypothesis evidence):** Pong GAR1 `-21.0` (all 5 episodes) vs MFEC `-18.4`; Maze fixed-layout 5/5 goals (6 steps each, fixed spawn caveat); Mario game `score` mean 100.0 / `progress_max` 898.0 / shaped native return 786.0 (`flag_get` 0/5).

## Rules for adding future phases

1. Copy [`../templates/experiment_report_template.md`](../templates/experiment_report_template.md) to `docs/experiments/phase-<x>/report.md`.
2. Create subfolders `phase-<x>/` before the first report artifact and store all tracked phase plots (`.png`, `<200 KB` preferred) and small summary CSVs (`<1 MB`) inside it using relative links.
3. Add a row to the table above with exact commit hash(es), frozen config SHA-256 (short), exact `n_seeds` per cell, and links to raw `results/<run_id>/` folders (paths for traceability, not committed).
4. Never edit a frozen config after running test seeds; never change primary endpoints silently after seeing test data (requires versioned protocol + researcher approval).
