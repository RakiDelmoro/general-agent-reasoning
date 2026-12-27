# Experiments Registry

This directory records phase experiments in order. Each completed phase gate gets its own self-contained folder containing `report.md` plus only small plots and summary CSVs derived from real logs in `results/`. Raw logs, checkpoints (`.pt`), and shared warm-up arrays (`.npz`) stay in git-ignored `results/`.

## Status and evidence summary

| Phase | Protocol / Config | Git commit | Seeds | Budgets (post-warm-up live frames) | Status | Report & results |
|---|---|---|---|---|---|---|
| **A** — Scaffold, workers, unit tests, smoke | `protocol_gar1_pixels_v1.md`, `gar1_default.yaml` (`sha256:23604cee…`) | tests+smoke tree committed as `c67e4aaf`; report `0639b88` (moved into `docs/` later) | `0` (smoke only) | 5,000 live decisions (~20k raw frames on skip 4, 5k on Maze) | **Complete — gate passed; stopped before B** | [phase-a/report.md](phase-a/report.md) |
| **B** — Validation calibration & freeze | pre-declared in `phase-b/pre_declaration.md` (commit `2b2b3b8`); writes `gar1_v1_frozen.yaml` (`sha256:8353b4c5…`) | calibration on `2b2b3b8`; report committed after run | Validation **only** `[101, 102, 103]` (zero test-seed runs) | 55.57 min compute (cap 56 min); ≤8 pre-declared configs; Stage 1 15k dec/seed, Stage 2 4k dec seed 101, Stage 3 9,181–10,745 dec/run | **Complete — stopped at gate; H2 substantive validation NEGATIVE despite mechanical label `SUPPORTED` (n=2 pairs, floor tie-noise; see report box)** | [phase-b/report.md](phase-b/report.md) |
| **B follow-up** — Pong mechanism diagnosis (pre-test-seed) | n/a (default GAR-1 & frozen config untouched) | diagnosis scripts on pre-launch commits | Validation **only** `[101, 102]` | ~35k–41k post-warm-up raw frames per stream; 6 streams + fixed-action references | **Complete — root causes of false surprise and non-selective switch signal identified; awaiting researcher choice on Phase C entry (Options A/B/C)** | [phase-b/diagnosis_report.md](phase-b/diagnosis_report.md) |
| **C** — Pong main comparisons (H1, H2) | `gar1_v1_frozen.yaml` (`sha256:8353b4c5…`) | pre-declared in `phase-c/pre_declaration.md` before launch | Test `[0,1,2]` (then `[3,4]` only by later explicit wave) | `[25k, 50k, 100k, 250k]` post-warm-up raw frames; wall-cap 225 min Wave 1 | **Wave 1 starting (Option A approved by researcher); live dashboard on port 8765** | [phase-c/pre_declaration.md](phase-c/pre_declaration.md) |
| **D** — Maze ablations, H3, H4, noisy-TV guard | frozen config + one-factor switches | pending | Test `[0,1,2]` (then `[3,4]` as budget allows) | `[5k, 10k, 25k, 50k]` steps (skip 1) | Not started | `phase-d/` (not created) |
| **E** — Mario stress test & live dashboard (H5) | `gar1_mario_frozen.yaml` hashed before test runs | pending | Test `[0,1,2]` min (5 preferred) | `[25k, 50k, 100k, 250k]` raw NES frames | Not started | `phase-e/` (not created) |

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
