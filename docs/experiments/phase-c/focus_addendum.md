# Phase C Focus Cutover Addendum (Researcher-Approved Option A)

Approved by researcher ("Go") after reviewing live seed-0 results and time-cap analysis.

## Reason for cutover

Wave 1 (`gar-phase-c`, 42 planned cells, 225-minute hard cap) had its wall cap on pace to fire **mid-way through `MFEC` stationary on seed 2**, before `Random` on seed 2 and **before any `aba_switch` (H2) runs**. Letting it hit that blind cap would have left incomplete 3-seed H1 data and zero H2 data after ~3.75 hours.

## Exact change (scheduling only — zero architecture/config changes)

- `gar/core/` and `configs/gar1_v1_frozen.yaml` are **unchanged**.
- The already-running Wave-1 cell `phaseC_pong_no_surprise_no_consol_stationary_s0` (`no_surprise_no_consol`, stationary, seed 0, part of the original Wave-1 `stat_p1` pre-declaration) is allowed to **finish to 250,000 post-warm-up raw frames and all 4 greedy eval budgets** and close its workers cleanly.
- Handoff mechanism: once that run crosses 249,000 post-warm-up raw frames (into its final 250k eval), `experiments/run_phase_c_focus.py` sends `SIGSTOP` to **only the Wave-1 queue parent PID**, lets the child `run_train` finish training, greedy evals, checkpoint saves, and worker cleanup normally, then delivers `SIGTERM` + `SIGCONT` to the paused parent so its graceful shutdown handler runs. No `run_train` process is killed mid-training.
- Wave-1 status JSON is copied (never deleted or modified) to `results/phase_c/matrix_status_wave1_at_cutover.json`.

## Pre-declared focus queue (executed by `experiments/run_phase_c_focus.py` in this exact order)

Runs sequentially (`parallel = 1`) on `cuda`, frozen config `configs/gar1_v1_frozen.yaml` (SHA-256 unchanged), shared 2,000-transition warm-up, 5 greedy eval episodes at budgets 25k / 50k / 100k / 250k post-warm-up raw frames on fixed eval seeds `[7000..7004]`:

1. **Stage 1 — complete 3-seed H1 core stationary table (8 cells):**
   - `seed = 1`: `GAR1_frozen`, `Pure_RuleBook_RLS`, `MFEC`, `Random` on `stationary`.
   - `seed = 2`: `GAR1_frozen`, `Pure_RuleBook_RLS`, `MFEC`, `Random` on `stationary`.
   - Combined with seed 0 already on disk (`GAR1_frozen` from `_s0_r1`, `Pure_RuleBook_RLS`, `MFEC`, `Random`), yields `n_seeds = 3` for all 4 core H1 arms.
2. **Stage 2 — initial H2 A→B→A comparison (4 cells):**
   - `seed = 0`: `GAR1_frozen`, `no_surprise_no_consol` on `aba_switch`.
   - `seed = 1`: `GAR1_frozen`, `no_surprise_no_consol` on `aba_switch`.
   - Evaluation uses active-perm greedy return at 100k (regime B) and restored-perm at 250k (regime A), with `eval_perm_id` recorded and verified per run.

**Budgets & stopping rules (fixed now):**
- Wall cap: **205 minutes**, checked **between cells only** (never mid-run on wall timer alone); per-cell cap **45 minutes**.
- All 12 focus cells have `status = completed` automatically skipped via on-disk `summary.json` + `run_meta.json` matching (never re-run, never overwritten; invalid or cap-interrupted folders are never treated as completed).
- Priority-2 stationary module ablations (`Pure_Scrapbook`, `GAR1_no_consolidation`, `GAR1_fixed_beta`, `no_surprise_with_consol`) and `no_surprise_no_consol` on stationary seeds 1–2 are **deferred** (status `pending` in combined dashboard board), consistent with the pre-registered H1 kill rule if GAR-1 core fails on stationary.
- All verdicts follow the already-committed `docs/experiments/phase-c/pre_declaration.md` H1/H2 rules; H2 explicitly reports `n_seeds` = 2 if seed 2 `aba_switch` was not reached.

## Live dashboard

`experiments/dashboard_server.py` (`http://localhost:8765`) now merges `results/phase_c/matrix_status.json` and `results/phase_c_focus/matrix_status.json` and reconciles every cell's status against completed `summary.json` files on disk, so completed Wave-1 runs and new focus runs all remain visible on the board and curves simultaneously.
