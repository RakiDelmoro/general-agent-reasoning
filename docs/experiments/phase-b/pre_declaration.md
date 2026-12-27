# Phase B Pre-Declaration — Pong Validation Calibration (committed BEFORE running)

**Status:** Pre-registered before any Phase B calibration run. Committed to git together with `experiments/calibrate.py` and `tests/test_phase_b_calibration.py` prior to execution. Its SHA-256 is recorded in `results/phase_b_calibration/calibration_summary.json` and the Phase B report.

## 1. Seed firewall and compute budget

- **Validation seeds ONLY:** `[101, 102, 103]`. Test seeds `[0, 1, 2, 3, 4]` are **never** stepped, reset, or used for shared warm-up in Phase B (`assert_validation_seeds` raises `ValueError` on any seed outside `[101,102,103]`; unit-tested).
- Environment: Pong, `frame_skip = 4`, sequential runs (`parallel = 1`), CUDA device. Fresh `GAR1` instance per run, replaying `run_shared_warmup(records)` from the cached `results/shared_warmup/pong_seed{S}.npz` (`PCG64(S + 300000)` random-policy records). Live loop starts at `client.reset(seed=S + 500000)`; episode-end reset uses `S + 500000 + steps_done`.
- Base config: `configs/gar1_default.yaml` (SHA-256 `23604ceee1fc50f2144637352cd58aea4faa07927c6d1b11689ab49838694a36`). Only `referee.open_thresh`, `referee.close_thresh`, and `policy.tau_close` vary across candidates. `configs/gar1_default.yaml` itself is never edited.
- **Hard wall-clock cap:** 56 minutes (`3360 s`). Stage 3 cells are launched in a pre-declared complete-pair order; no new Stage 3 run is launched after 94% of the hard cap. Any unlaunched cells are recorded in `pending_cells` and reported explicitly. Every cell writes its JSON result to `results/phase_b_calibration/runs/` immediately on completion.

## 2. Explicit Phase B deviations from test schedule (allowed by Section 1 Rule 7: "validation switch schedules only")

1. **Validation-only A→B schedule in Stage 3:** `t1` drawn from `UniformInt[6000, 8000)` **total decision steps including the 2,000 warm-up** using scorer `PCG64(seed + 100000)` — i.e., `4,000–6,000` post-warm-up regime-A decisions before Switch 1. Justification: protocol test Switch 1 (`UniformInt[15000, 20000]` total decision steps) would cost `15,000+` pre-switch decisions (~3.5 min including warm-up replay) per run, making 12 multi-seed ON/OFF paired A→B runs exceed the 60-minute cap. Phase C test runs still use the unchanged pre-registered `SwitchSchedule` (`[15000, 20000]`).
2. **Stage 3 covers A → B only (Switch 1 + 5,000 post-switch live decisions).** Switch 2 (B → A recovery) is not tested in Stage 3 to stay within budget; it remains pre-registered and is tested in Phase C. Disclosed as a Phase B limitation.
3. **Stage 2 screen uses validation seed `101` only** (all 8 candidates on a single shared screen seed). Rationale: screens all 8 cells inside ~8.5 minutes so Stage 3 keeps 3-seed paired ON/OFF comparisons.
4. **Greedy eval in Phase B uses 3 episodes** on fixed eval seeds `[7000, 7001, 7002]` (a subset of the protocol's `[7000..7004]`) on separate persistent eval workers, `max_raw_frames = 20,000` per episode (cap hits logged via `ended_reason`). Permutations on eval workers are set explicitly via scorer-side `set_perm` before reset: `P_A = [0,1,2,3]`, `P_B = [0,1,3,2]` (`UP`↔`DOWN` swap, reduced indices `(2,3)`). Agent never sees permutations or eval labels.

## 3. Stage 1 — Stationary distributions (default config)

- Default config on seeds `101, 102, 103`, schedule `stationary`, `15,000` post-warm-up decisions each (live safety cap `230 s`; ~60k raw frames per seed at ~80 dec/s).
- Logs full per-step `s_t`, `s_fast`, `d1`, `lev`, `mode` arrays to `results/phase_b_calibration/stage1_stationary_default_seed{S}_series.npz`, plus quantiles (mean, std, p50, p90, p95, p99, p99.5, max), stationary Surprise time %, Surprise openings, chapter count, tidy count/ms, training episode returns, lens hash before/after, and throughput.
- Aggregates for grid construction: median across the 3 seeds of `s_fast.p99` (`q99`), `s_fast.p99_5` (`q995`), and `d1.p50` (`d1_p50`).

## 4. Stage 2 — Deterministic 8-cell grid and stationary screen

Exact deterministic formula (implemented in `build_candidate_grid`):
- `o0 = 2.5, c0 = 1.4` (default).
- `o1 = max(2.6, round(q99, 2))`.
- `o2 = max(2.8, round(q995, 2))`.
- `o3 = round(1.2 * o2, 2)`.
- Four `(open, close)` pairs after enforcing `close = min(close, round(open - 0.2, 2))` and `assert close < open`:
  - `P0 = (2.5, 1.4)`
  - `P1 = (o1, min(1.4, round(0.55*o1, 2)))`
  - `P2 = (o2, min(max(1.2, round(0.6*o2, 2)), round(o2 - 0.2, 2)))`
  - `P3 = (o3, min(max(1.3, round(0.55*o3, 2)), round(o3 - 0.2, 2)))`
- Two `tau_close` values: `0.1` (default) and `tau_alt = round(clip(0.5 * d1_p50, 0.02, 0.09), 4)` (guaranteed `≠ 0.1`).
- Grid order: nested loop `for pair in (P0, P1, P2, P3): for tau in (0.1, tau_alt):` → **8 candidates**, with index `0` explicitly forced to exact default `(2.5, 1.4, 0.1)`. Written to `results/phase_b_calibration/pre_declared_grid.json` before any Stage 2 run.

Screen protocol: each of the 8 candidates runs `stationary` on seed `101` for `4,000` post-warm-up decisions (live safety cap `85 s`). Metric per candidate: `surprise_time_pct` = Surprise steps / steps done × 100. `stage2_screen.json` saved after each cell.

**Shortlist selection (`select_surprise_on_pair`) — fixed before Stage 3:**
- `eligible` = candidates with seed-101 `surprise_time_pct < 2.0`.
- If `len(eligible) >= 2`: pick `cfg_low` = lowest `surprise_time_pct` among eligible (tie-break: smallest grid index) and `cfg_high` = highest `surprise_time_pct` among eligible excluding `cfg_low` (tie-break: smallest grid index). Final slots `slot 0 = cfg_low`, `slot 1 = cfg_high` (ordered by ascending `surprise_time_pct`). This brackets low-false-alarm vs highest-sensitivity-under-budget settings instead of selecting only "never surprises".
- If `len(eligible) < 2`: keep those `eligible` (0 or 1) and fill remaining slots from non-selected candidates by smallest `abs(surprise_time_pct - 1.0)` (closeness to the 1% midpoint of the `<2%` budget; tie-break smallest grid index), then order the two slots by ascending `surprise_time_pct`.

## 5. Stage 3 — A → B recovery against paired NoSurprise twin

- Two selected configs × `{Surprise ON, Surprise OFF twin}` × seeds `[101, 102, 103]` = 12 runs.
- **OFF twin (`make_no_surprise_twin`):** identical config to ON except `referee.use_surprise_plasticity = False` and `referee.use_chapter_tags = False` (chapter tags are already False by default; `use_consolidation`, `tau_close`, and all other fields are held fixed so only Surprise plasticity toggles).
- Run length: post-warm-up live decisions until `total_dec == t1 + 5000`, i.e., `(t1 - 2000) + 5000` = `9,000–11,000` post-warm-up decisions (mean ~10,000). Live safety cap `185 s` (any run hitting the cap sets `truncated_by_time_budget = True` and is excluded from complete paired metrics).
- Scorer applies `perm` before `act()` on `total_dec = 2000 + steps_done` via `ValidationABASchedule.perm_at` (`P_A` before `t1`, `P_B` at and after `t1`). Switch permutations are never sent to the agent and are logged scorer-side.
- Greedy checkpoints (3 episodes each at seeds `7000..7002`):
  - **Pre-switch (at `total_dec == t1` before stepping training env on that step):** `pre_on_permA` under `P_A`, `pre_on_permB` under `P_B`.
  - **Post-switch (after the 5,000 live post-switch decisions):** `post_on_permB` under `P_B`, `post_on_permA` under `P_A`.
- Per-run derived metrics:
  - `b_gain = greedy_post_permB_mean - greedy_pre_permB_mean` (improvement on regime-B controls after adaptation window; positive = recovered/improved under B).
  - `retention_gap = greedy_post_permB_mean - greedy_post_permA_mean` (specialization to current perm vs retention of A).
  - `post_switch_train_mean_step_reward` (online training reward per step after Switch 1, auxiliary dense signal).
- **Primary paired endpoint per complete pair `(seed, slot)`:** `paired_b_gain_delta = b_gain(ON) - b_gain(OFF)`. A pair counts as complete iff both ON and OFF exist, neither hit the live time cap, and both have identical `steps_done`. `mean_paired_delta` is the mean over complete pairs (exact `n_paired_seeds` reported).

## 6. Frozen config selection rule (`select_frozen_candidate`)

- Candidate (from `{selected slot 0, selected slot 1}`) is **SUPPORTED on validation** iff:
  1. its Stage 2 seed-101 stationary `surprise_time_pct < 2.0`, AND
  2. its `mean_paired_delta` over complete paired seeds is not `None` and **`> 0.0`** (Surprise ON beats its OFF twin on B recovery).
- Among supported candidates choose highest `mean_paired_delta` (tie-break: lower `stage2_surprise_pct`, then lower grid index). Set `h2_validation_status = "SUPPORTED_ON_VALIDATION"`.
- If **neither** is supported: choose the candidate with **lowest Stage 2 seed-101 `surprise_time_pct`** (tie-break: higher `mean_paired_delta` when present, then lower grid index) and set `h2_validation_status = "NOT_SUPPORTED_ON_VALIDATION"`. This negative status MUST be stated prominently in `report.md` and the user summary — it is a direct pre-registered warning about H2 prior to spending test-seed compute in Phase C, never spun as a win.

Write frozen config to `configs/gar1_v1_frozen.yaml` once (`yaml.safe_dump(sort_keys=False)`), verify strict `load_config` round-trip, compute SHA-256, and never edit it after freezing. Full report (`docs/experiments/phase-b/report.md`) with distribution tables, pre-declared vs measured values, plots from saved `.npz`/JSON only, Negative & Null Results, and Limitations follows after the run completes.

## 7. Validation of the script before pre-commit

Unit tests in `tests/test_phase_b_calibration.py` (no workers, run pre-commit) verify seed firewall, schedule timing/permutation, grid count/default/hysteresis invariants, `tau_close` key placement under `policy`, OFF twin one-factor isolation, shortlist bracket & fill rules, and `NOT_SUPPORTED_ON_VALIDATION` fallback logic.
