# Phase B Report — Pong Validation Calibration and Config Freeze

**Gate status: COMPLETE — frozen config written and hashed; STOPPED at Phase B gate. Phase C has not been started.**

:::important Read this first — two different statements are both true
1. **Literal mechanical rule output (pre-declared before running):** `select_frozen_candidate` chose **grid index 3** (`open_thresh=9.51`, `close_thresh=1.4`, `tau_close=0.0302`) and stamped `h2_validation_status = "SUPPORTED_ON_VALIDATION"` in `calibration_summary.json`, because its Stage 2 seed-101 stationary Surprise rate was `1.95% < 2.0%` and its `mean_paired_delta` was `+0.5 > 0` over **2** complete seed pairs (`[0.0, +1.0]`).
2. **Substantive scientific interpretation of that evidence: H2 is NOT convincingly supported on validation.** Surprise ON's own absolute B-return gain on grid 3 was **`0.0` on both paired seeds**; the `+1.0` delta came solely from the OFF twin fluctuating from `-20` to `-21` on one eval episode on seed 102. In the ±500-decision window around Switch 1, **Surprise mode was active 0.0% of steps in every Stage 3 run**. Grid 3 opened Surprise only twice per ~10,000-step run, both outside the switch window. Seed 103's pair for grid 3 was not run due to the hard time cap. The positive label is tie-noise at Pong's `-21` floor, not demonstrated switch-triggered adaptation.

Per protocol and Section 0 authority rules, `configs/gar1_v1_frozen.yaml` is **left byte-identical to what the pre-declared script wrote** (we do not rewrite selection rules after seeing data). This discrepancy is surfaced openly so the researcher decides Phase C go/no-go with full information.
:::

## 1. Provenance, seeds, and hashes

| Item | Value |
|---|---|
| Git commit at calibration start | `2b2b3b8f207c46d43ec8c605e99ab4ea4f5a519d` (`phase-b: pre-declare validation calibration rules, grid formula, and script before running`), `git_dirty_at_start = false` |
| Pre-declaration file & SHA-256 | `docs/experiments/phase-b/pre_declaration.md`, SHA-256 `6ff0e917d464b4a5963227073c0872d9d8e5716afced28bbaa22d7ed87b7734c` (committed in `2b2b3b8` before any run) |
| `experiments/calibrate.py` SHA-256 | `69d9eb4b9f1fe3a5e78ded76e1e2b3aa8a70781c237598434043dfeaf4ce86ee` |
| Default config SHA-256 (unchanged after run) | `configs/gar1_default.yaml` = `23604ceee1fc50f2144637352cd58aea4faa07927c6d1b11689ab49838694a36` |
| **Frozen config path & SHA-256** | **`configs/gar1_v1_frozen.yaml` = `8353b4c582b042088703ea63fe042bf191e5f134f9182365c55247a3fa897d3d`** (strict `load_config` round-trip verified; semantic diff vs default is ONLY `referee.open_thresh: 2.5 → 9.51` and `policy.tau_close: 0.1 → 0.0302`; `close_thresh` stays `1.4`) |
| Validation seeds used | `[101, 102, 103]` ONLY. Test seeds `[0, 1, 2, 3, 4]` were never reset, stepped, or warmed up in Phase B (`assert_validation_seeds` firewall, unit-tested). |
| Shared warm-up SHA-256 | seed 101: `c021420c15cd62931e7efd86751b59d2577fbd17c414654531f1d4df0abe082d`; seed 102: `fa34c45089c901132ed1d52e3ae2485ec27f830cd77fed423ef71d3c75cb577f`; seed 103: `6d9812d1fb47df91043fb13e6ca061e6a1c9f7f16c0870361752237e22292ba7` (`results/shared_warmup/pong_seed{S}.npz`, generated in 16.3 s total) |
| Wall-clock time | **55.57 minutes** total (hard cap 56 min internal, 60 min external). Exited `0`. |
| Pre-run tests | `tests/test_phase_b_calibration.py` + `tests/test_firewall.py`: **6 passed** before pre-declaration commit. |

## 2. Stage 1 — Stationary Pong distributions (default config, 15,000 post-warm-up decisions per seed)

`configs/gar1_default.yaml` (`open=2.5, close=1.4, tau_close=0.1`). Post-warm-up live raw frames per seed: **59,993 / 59,988 / 59,996** (`frame_skip=4`). Per-step arrays saved in `results/phase_b_calibration/stage1_stationary_default_seed{S}_series.npz`; CSV table: [`stage1_distributions.csv`](stage1_distributions.csv).

### `s_t` and `s_fast` quantiles

| Seed | `s_t` mean / std | `s_t` p50 / p90 / p95 | `s_t` p99 / p99.5 / max | `s_fast` mean / std | `s_fast` p50 / p90 / p95 | `s_fast` p99 / p99.5 / max | Stationary Surprise % | Surprise openings | Chapters |
|---|---|---|---|---|---|---|---|---:|---:|---:|
| 101 | 0.897 / 3.234 | 0.214 / 1.945 / 3.844 | 10.94 / 15.51 / 198.87 | 0.897 / 1.892 | 0.327 / 2.174 / 3.723 | 9.106 / 12.615 / 40.404 | **7.487%** | 23 | 0 |
| 102 | 0.881 / 2.881 | 0.159 / 2.086 / 4.340 | 11.78 / 16.71 / 110.00 | 0.882 / 1.943 | 0.253 / 2.227 / 4.159 | 9.514 / 12.540 / 36.592 | **7.153%** | 20 | 0 |
| 103 | 0.931 / 3.961 | 0.154 / 1.265 / 4.105 | 16.06 / 24.20 / 177.81 | 0.931 / 2.514 | 0.239 / 1.888 / 4.465 | 13.741 / 17.657 / 50.032 | **7.027%** | 25 | 0 |
| Median | 0.897 / 3.234 | 0.159 / 1.945 / 4.105 | 11.78 / 16.71 / 177.81 | 0.897 / 1.943 | 0.253 / 2.174 / 4.105 | 9.514 / 12.615 / 40.404 | **7.153%** | 23 | 0 |

Chapters are 0 because `referee.use_chapter_tags` defaults to `False` in the given config (not evidence about chapter tagging). Confidence-gate diagnostics computed from logged `d1`: `conf_mem = exp(-d1/0.05)` exceeded `conf_thresh = 0.5` on **36.5% (seed 101), 53.1% (102), 33.6% (103)** of steps — `d1` is small on average (`p50 = 0.029–0.064`, `p90 ≈ 0.20–0.21`), so the memory-confidence path is active on roughly half of all stationary frames and can satisfy `was_confident` alongside `conf_rb`.

### `d1` and `lev` quantiles

| Seed | `d1` mean / p50 / p90 / p99 | `lev` mean / p50 / p90 / p99 | `lev` max | Mean train ep return | Train throughput | Quiet tidy count |
|---|---|---|---:|---:|---:|---:|
| 101 | 0.0873 / 0.0604 / 0.2143 / 0.4022 | 1.336 / 0.178 / 1.785 / 21.96 | 430.66 | **-20.688** | 76.25 dec/s | 12 |
| 102 | 0.0683 / 0.0294 / 0.2010 / 0.4068 | 1.083 / 0.191 / 1.509 / 17.62 | 241.85 | **-20.500** | 78.68 dec/s | 11 |
| 103 | 0.0876 / 0.0643 / 0.2011 / 0.4042 | 2.936 / 0.179 / 1.624 / 74.67 | 549.36 | **-20.882** | 76.42 dec/s | 13 |

- `s_fast` is **heavily right-skewed**: median ~`0.25` vs p99.5 ~`12.6` and max `36.6–50.0`. Default `open_thresh = 2.5` sits only slightly above the stationary p90 (`~2.0–2.2`), so ordinary stationary bursts routinely exceed it (`7.0–7.5%` of all stationary steps in Surprise, far above the `<2%` target).
- **Pong core learning warning on validation:** over ~60,000 post-warm-up raw frames, default GAR-1's mean online training episode return stayed at `-20.5` to `-20.9` (near the `-21` maximum-loss floor; it rarely scores a point). This is a validation-only observation on default untuned config, **not** the pre-registered H1 kill test (which is at 100k/250k raw frames on test seeds).

![Stationary s_fast and Stage 2 screen](fig1_stationary_and_stage2.png)

## 3. Stage 2 — Pre-declared 8-cell grid and seed-101 stationary screen

Formula inputs computed from Stage 1 medians: `q99 = 9.51385`, `q995 = 12.61476`, `d1_p50 = 0.060429` → `tau_alt = round(clip(0.5*0.060429, 0.02, 0.09), 4) = 0.0302`. Grid saved to `results/phase_b_calibration/pre_declared_grid.json` before any Stage 2 run; CSV: [`stage2_screen.csv`](stage2_screen.csv).

Each candidate ran `4,000` post-warm-up stationary decisions on validation seed `101` (`~16,000` raw frames, all completed 4,000 steps, none time-truncated):

| Grid | `open` | `close` | `tau_close` | Stationary Surprise % (seed 101) | Surprise openings | `< 2%` eligible? | Notes |
|---:|---:|---:|---:|---:|---:|---|---|
| g0 | 2.50 | 1.40 | 0.1 | 11.95% | 11 | No | Default triple. Over its first 4,000 steps of Stage 1 seed 101 it also ran ~11.95%; over 15,000 steps it was 7.49% (rate declines as `noise2` EMA adapts over time — see Limitations). |
| g1 | 2.50 | 1.40 | 0.0302 | 12.075% | 10 | No | Lower `tau_close` alone does **not** calm stationary Surprise (12.075% vs 11.95%). |
| g2 | 9.51 | 1.40 | 0.1 | 0.55% | 1 | Yes | Only 1 opening in 4,000 steps. |
| **g3** | **9.51** | **1.40** | **0.0302** | **1.95%** | **2** | **Yes (borderline)** | Selected `slot 1` (`cfg_high` = highest Surprise % among `<2%` passers). Only 4 Surprise steps below the 2% cutoff. |
| g4 | 12.61 | 7.57 | 0.1 | 0.0% | 0 | Yes | Selected `slot 0` (`cfg_low` = lowest Surprise % = 0.0%, smallest grid index among 0%-openers). |
| g5 | 12.61 | 7.57 | 0.0302 | 0.0% | 0 | Yes | 0 openings. |
| g6 | 15.13 | 8.32 | 0.1 | 0.0% | 0 | Yes | 0 openings. |
| g7 | 15.13 | 8.32 | 0.0302 | 0.0% | 0 | Yes | 0 openings. |

Shortlist (`select_surprise_on_pair`, `two_eligible_bracket_min_and_max_below_2pct` over 6 eligible cells): `slot 0 = g4` (lowest stationary Surprise %), `slot 1 = g3` (highest stationary Surprise % still `<2%`).

## 4. Stage 3 — A → B validation streams: Surprise ON vs paired OFF twin

Validation-only schedule (`PCG64(seed + 100000)`, `t1 ~ UniformInt[6000, 8000)` total decision steps including warm-up):
- seed 101: `t1 = 6181` (`4,181` post-warm-up regime-A decisions), target total post-warm-up decisions = `t1 - 2000 + 5000 = 9,181`.
- seed 102: `t1 = 7745` (`5,745` post-warm-up regime-A decisions), target = `10,745`.
- seed 103: `t1 = 7092` (`5,092` post-warm-up regime-A decisions), target = `10,092`.

All 10 launched Stage 3 runs completed their exact target `steps_done` with `truncated_by_time_budget = False` and `lens_unchanged_since_freeze = True`. Two pre-declared cells (seed 103 slot 1 `ON` and `OFF`) were **not launched** because elapsed time crossed the pre-declared 94% hard-cap launch cutoff — recorded in `calibration_summary.json` under `pending_cells`, never silently omitted. CSV: [`stage3_paired_recovery.csv`](stage3_paired_recovery.csv).

### Per-run results (greedy returns are means over 3 episodes at eval seeds `7000..7002`)

| Slot / polarity / grid | Seed | `steps_done` | Surprise % (whole run) | Surprise openings | Window `[-500,+500]` around `t1` in Surprise | `max_memory_size` | Tidy count | Pre `permA` | Pre `permB` | Post `permB` | Post `permA` | `b_gain` on `permB` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| slot 0 ON (g4) | 101 | 9,181 | 0.00% | 0 | 0.0% | 9,850 | 8 | -21 | -21 | -20 | -21 | +1.0 |
| slot 0 OFF (g4) | 101 | 9,181 | 0.00% | 0 | 0.0% | 9,850 | 8 | -21 | -21 | -20 | -21 | +1.0 |
| slot 0 ON (g4) | 102 | 10,745 | 0.00% | 0 | 0.0% | 11,398 | 10 | -21 | -21 | -21 | -20 | 0.0 |
| slot 0 OFF (g4) | 102 | 10,745 | 0.00% | 0 | 0.0% | 11,398 | 10 | -21 | -21 | -21 | -20 | 0.0 |
| slot 0 ON (g4) | 103 | 10,092 | 0.00% | 0 | 0.0% | 10,210 | 9 | -21 | -20 | -20 | -21 | 0.0 |
| slot 0 OFF (g4) | 103 | 10,092 | 0.00% | 0 | 0.0% | 10,210 | 9 | -21 | -20 | -20 | -21 | 0.0 |
| slot 1 ON (g3) | 101 | 9,181 | 0.85% | 2 | 0.0% | 10,036 | 8 | -21 | -21 | -21 | -21 | 0.0 |
| slot 1 OFF (g3) | 101 | 9,181 | 0.00% | 0 | 0.0% | 10,193 | 7 | -21 | -21 | -21 | -21 | 0.0 |
| slot 1 ON (g3) | 102 | 10,745 | 0.87% | 2 | 0.0% | 11,889 | 9 | -21 | -21 | -21 | -21 | 0.0 |
| slot 1 OFF (g3) | 102 | 10,745 | 0.00% | 0 | 0.0% | 11,850 | 8 | -21 | -20 | -21 | -21 | -1.0 |
| slot 1 ON / OFF (g3) | 103 | **pending** | — | — | — | — | — | — | — | — | — | — |

Key facts from the table:
- **g4 (`open=12.61`) never opened Surprise at all on any seed.** Because Surprise never activated, `lambda_rls` and `alpha_mem` never changed and the ON and OFF runs are **mathematically identical** — confirmed by identical `steps_done`, episode returns, note sizes, and greedy returns (a strong determinism check). `paired_b_gain_delta = [0.0, 0.0, 0.0]`, mean `0.0`.
- **g3 (`open=9.51`) opened Surprise twice per run, never near Switch 1** (`0.0%` of steps in `[-500, +500]` around `t1` were in Surprise mode for every run). Its 2 openings occurred at non-switch moments earlier in the stream.
- **The `+0.5` mean paired delta of g3 is a single 1-point episode fluctuation:** on seed 102 the OFF twin's 3-episode pre-switch mean on `permB` happened to be `-20` (one episode scored `-19` or equivalent — per-episode values `pre_permB_off` mean `-20` vs post `-21`), making `b_gain_off = -1.0` while ON had `b_gain_on = 0.0`. On seed 101 both had `b_gain = 0.0`.
- **Online post-switch training reward per step after Switch 1:** g3 ON `-0.024` (seed 101) and `-0.026` (seed 102) vs OFF `-0.024` and `-0.022` — ON equal on seed 101 and slightly worse on seed 102. g4 ON and OFF were identical (`-0.022/-0.022`, `-0.019/-0.019`, `-0.024/-0.024`).
- **Did the hidden swap change `s_fast`?** Transiently, and inconsistently across seeds:
  - g4 OFF runs `s_fast` pre-t1 mean → post-t1 (first 200 dec) mean: seed 101 `0.46 → 3.99` (median `0.25 → 0.55`), seed 102 `0.28 → 2.56` (median `0.25 → 1.71`), **seed 103 `1.29 → 0.33` (median `0.23 → 0.17` — decreased)**.
  - Even on seeds 101/102, post-switch median `s_fast` (`0.55` and `1.71`) stayed below `open_thresh = 9.51` and `9.51/2.5`; isolated 25-decision mean spikes reached ~`8.6–11.9` after `t1` in some bins but also reached comparable values *before* `t1` (e.g., g3 seed 101 pre-switch peak `6.2` around `-300`, seed 103 slot 0 pre-switch peak `10.6` around `-100` in Fig. 2). Stationary `s_fast` max was `36–50`, larger than any post-switch mean spike.

![s_fast around Switch 1](fig2_sfast_around_switch1.png)

![Stage 3 paired recovery](fig3_stage3_recovery.png)

## 5. Frozen config and exact selection audit

- `configs/gar1_v1_frozen.yaml` SHA-256: `8353b4c582b042088703ea63fe042bf191e5f134f9182365c55247a3fa897d3d`.
- Values changed vs `configs/gar1_default.yaml`: `referee.open_thresh = 9.51`, `policy.tau_close = 0.0302` (all other parameters identical; `referee.close_thresh = 1.4`, `referee.use_consolidation = True`, `referee.use_surprise_plasticity = True`, `referee.use_chapter_tags = False`).
- `experiments/run_train.py --arm GAR1_frozen` automatically loads `configs/gar1_v1_frozen.yaml` when no `--config` override is given (verified in code lines 688–689).
- **Never edit `configs/gar1_v1_frozen.yaml` after this commit.** If any future Phase C/D experiment adopts a different config, it must go in a new versioned file with its own SHA-256 and explicit user approval.

## 6. Resource and operational diagnostics

- **Throughput:** Stage 1 pure live loops (no embedded greedy evals) ran at **76.25–78.68 dec/s** (~305–315 raw frames/s at skip 4). Stage 3 reported `live_dec_per_s` of `56.6–60.6` because its timing window included 6 pre-switch greedy evaluation episodes run inside the loop before Switch 1.
- **Warm-up cost per fresh agent:** `run_shared_warmup` (2,000 shared transitions + lens freeze + one causal replay into books) took **8.93–11.41 s** per run.
- **Memory bounds:** maximum Scrapbook `size` across all Phase B runs was **11,889 notes** (hard cap 20,000). Preallocated tensor footprints remained fixed (enforced by tests). Peak CUDA tensor memory was **not** separately instrumented inside `calibrate.py` per run (limitation; Phase A measured 402.66 MiB on the same GAR-1 tensor shapes).
- **Tidy-up:** Quiet Tidy-Up triggered 7–13 times per stationary Stage 1 run and 7–10 times per Stage 3 run without pointer changes or non-finite values.
- **Process hygiene & seed integrity:** all training and eval `WorkerClient` instances closed in `finally` blocks; no test seeds were used; frozen YAML hash re-verified after plotting (`8353b4c5…`).

## Exact commands to reproduce

```bash
# Pre-declared rules unit tests
.venv/bin/python -m pytest -q tests/test_phase_b_calibration.py tests/test_firewall.py

# Full calibration (runs validation seeds 101, 102, 103 ONLY; refuses test seeds)
# Note: resumes/reuses per-run JSONs already present in results/phase_b_calibration/runs/
.venv/bin/python -u -m experiments.calibrate --device cuda --hard-cap-min 56

# Rebuild plots and summary CSVs from logged files only
.venv/bin/python -m experiments.plot_phase_b

# Verify frozen config hash
sha256sum configs/gar1_v1_frozen.yaml
# Expected: 8353b4c582b042088703ea63fe042bf191e5f134f9182365c55247a3fa897d3d
```

## Negative & Null Results

1. **Default GAR-1 fails the stationary false-alarm target badly:** `7.03%–7.49%` Surprise time over 15,000 stationary post-warm-up decisions on validation seeds `101–103` (target `<2%`), and `11.95%` on the first 4,000 decisions of seed 101. `open=2.5, close=1.4` is uncalibrated for stationary Pong.
2. **Suppressing false alarms suppressed switch response along with them.** Candidates that achieved `<2%` stationary Surprise on seed 101 either never opened Surprise during A→B runs at all (`g4` 0 openings on all 3 seeds; `g5–g7` 0 openings in screen) or opened ~2 times per run at non-switch times (`g3`), with **0.0% Surprise activity in the ±500-decision window around the actual hidden control swap**.
3. **H2 (Surprise plasticity earns its place) is not substantively supported on Phase B validation evidence.** Although the pre-declared mechanical scoring rule labeled `g3` `SUPPORTED_ON_VALIDATION` (`mean_paired_delta = +0.5` over `n_paired_seeds = 2`), Surprise ON achieved `b_gain = 0.0` on both paired seeds and its positive paired delta came entirely from an OFF-twin `-20`→`-21` fluctuation. On seed 102 ON's post-switch mean step reward (`-0.026`) was slightly worse than OFF (`-0.022`). For `g4` (3 complete pairs), ON and OFF were identical (`delta = 0` everywhere).
4. **Default GAR-1 remained near the Pong performance floor across all Phase B validation budgets tested** (greedy returns `-20` or `-21` on virtually every episode, both pre- and post-switch, under both `permA` and `permB`, for ON and OFF). `permA` vs `permB` pre-switch returns were both `-21` for almost every snapshot — at this performance level, swapping `UP` and `DOWN` barely changes greedy return because the un-adapted policy is already conceding nearly every point.
5. **`tau_close` reduction did not reduce Surprise openings on stationary streams** (`g0` 11.95% vs `g1` 12.075% on seed 101), confirming Surprise frequency is governed by `open_thresh`/`close_thresh` and prediction-error statistics, with `tau_close` only acting indirectly via policy trajectory.

## Limitations

1. **Stage 3 covered A → B (Switch 1) only** on a validation-only earlier switch schedule (`t1 ∈ [6181, 7745]` total decision steps vs protocol test `t1 ∈ [15000, 20000]`). B → A return-to-original-dynamics adaptation (Switch 2) and behavior at test switch timing were not measured in Phase B (explicitly pre-declared for budget reasons; tested in Phase C if run).
2. **Stage 2 `<2%` eligibility screen used 1 seed (101) and only 4,000 decisions.** Stationary Surprise rate depends strongly on stream length: `g0` was `11.95%` over the first 4,000 steps but `7.49%` over 15,000 steps on the same seed (as `noise2` EMA and lens statistics equilibrate, and as policy behavior changes). Consequently `g3`'s `1.95%` on 4,000 steps does **not** establish that its 15,000-step or 3-seed stationary Surprise rate is `<2%` — that 3-seed stationary rate for `g3` is **unmeasured**.
3. **Unequal paired sample sizes:** `g3` had `n_paired_seeds = 2` (seed 103 cells unlaunched under hard cap) while `g4` had `n_paired_seeds = 3`. Greedy evaluation used 3 episodes at seeds `7000–7002` (vs protocol's 5 at `7000–7004`), and Pong returns quantize to integers (`-21`, `-20`, …), making small-sample means very coarse and noisy.
4. **Floor-policy regime makes post-switch greedy return a weak recovery signal:** when pre-switch greedy return is already `-21` on both `permA` and `permB`, A→B manipulation cannot produce a measurable drop-and-recover curve (ceiling/floor insensitivity). Training returns and `s_fast` traces were therefore essential context.
5. **Peak VRAM not logged per run inside `calibrate.py`** (only note `size` and timing; Phase A's instrumented VRAM figure applies to identical fixed tensor allocations).
6. **Frozen config selection rule optimized a proxy at floor:** `b_gain` on `permB` can be dominated by ±1 episode noise when returns sit at `-21`. We report the exact pre-declared output without post-hoc editing; any alternative rule must be proposed openly as a new pre-declared calibration version.

## Decision points for the researcher before Phase C (nothing executed past Phase B)

- **Option A — Run Phase C as pre-registered using `configs/gar1_v1_frozen.yaml` (with the caveats above attached to H2).**
  This gives official test-seed H1/H2 verdicts on the frozen config and honors pre-registration. Budget reality at measured ~76–78 pure-live dec/s: 250,000 post-warm-up raw frames = 62,500 decisions ≈ **13.5 min pure live per run** (~15 min including warm-up replay and 4×5 greedy eval checkpoints). Therefore a **4-hour cap** cannot run all Priority-1 arms on *both* `stationary` and `aba_switch` for 3 seeds (~7–7.5 h needed). A concrete ≤4-hour cell plan (e.g., which arms/schedules get all 4 budgets vs truncated budget lists) must be pre-declared and approved by you before launch.
- **Option B — Pause test-seed experiments and diagnose Pong core learning / Surprise signal on validation seeds first (recommended by engineering evidence).**
  Two independent validation signals warn that Phase C on the current config risks burning ~4 hours to confirm floor performance: (i) GAR-1 training returns after ~60k post-warm-up raw frames are still `-20.5` to `-20.9`, and (ii) Surprise plasticity did not activate at the hidden control swaps for any calibrated `<2%` candidate. Diagnosis candidates (all only as **named variants behind new default-OFF switches / separate config files**, never altering GAR-1 default silently) include investigating action-conditioned prediction residuals, the mathematically inert scalar count bonus, exploration, and what visual features change under UP/DOWN swaps. Any new calibration after seeing Phase B data must be pre-declared in a **new** pre-declaration document that openly states it follows Phase B inspection.
- **Option C — Re-run a short, switch-focused validation calibration as an explicit v2 pre-declaration** (e.g., longer stationary screens on all 3 validation seeds, denser eval episodes, or measuring switch-localized `s_fast` response rather than floor-bound `b_gain`), committed before its runs, leaving `gar1_v1_frozen.yaml` archived untouched and producing a new versioned frozen file if approved.
