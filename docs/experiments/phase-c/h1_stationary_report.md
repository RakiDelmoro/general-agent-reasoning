# Phase C — Stationary H1 Report (3 Test Seeds, Frozen Config)

**Status:** **Stationary H1 complete (`n_seeds = 3` for all four core arms). H1 verdict: FALSIFIED. Pre-registered H1 kill rule TRIGGERED.**
**H2 status:** `aba_switch` core twin runs (`GAR1_frozen` vs `no_surprise_no_consol` on test seeds 0 and 1) are **running now** under the pre-committed focus cutover; a separate H2 completion report will follow once all four finish.

## Provenance & protocol fields (required for every results table)

- **Frozen config file:** `configs/gar1_v1_frozen.yaml`, SHA-256 **`8353b4c582b042088703ea63fe042bf191e5f134f9182365c55247a3fa897d3d`** (short `8353b4c582b0`), hash-verified unchanged after H1 runs.
- **Frozen thresholds:** `open_thresh = 9.51`, `close_thresh = 1.4`, `tau_close = 0.0302` (chosen on validation seeds 101–103 only, with substantive caveats disclosed in Phase B report and D-018).
- **Git commits across H1 runs:** `039c8de2c6e1`, `5075624e2d`, `84f942f8f8e8`. Verified `git diff` across those commits restricted to `gar/core` and `configs/gar1_v1_frozen.yaml` is **empty** (zero architecture or frozen-config drift). Every run's `run_meta.json` has `git_dirty_at_start: false`.
- **Seeds:** test seeds `[0, 1, 2]` only. `n_seeds = 3` per cell. Five greedy evaluation episodes per checkpoint on fixed evaluation seeds `[7000, 7001, 7002, 7003, 7004]` in separate `eval_env` instances (`eval_mode=True`, `eps=0`, count bonus `0`, zero learning).
- **Budgets:** post-warm-up live raw environment frames `[25000, 50000, 100000, 250000]` after the shared 2,000-transition warm-up (7,997 shared warm-up raw frames). Post-warm-up decision steps at 250k ≈ **62,507–62,514** (frame skip 4). (Exact logged `budget_raw_frames` may differ from target by 0–3 raw frames because of mid-skip episode boundaries; all grouping uses `budget_target_raw_frames`.)
- **Reward mode:** native raw ALE game points (`+1` score, `-1` concede; `-21` = 0 points scored in a 0–21 game). Identical across arms.
- **Shared warm-up & lens parity (verified):** for each seed, `GAR1_frozen`, `Pure_RuleBook_RLS`, and `MFEC` have **1 unique `lens_sha256`** and **1 unique `shared_warmup_sha256`**:
  - Seed 0 lens SHA: `b35f546533b33600c8b4380de033d02fe7da5af0ccb81885a73929249b038586`
  - Seed 1 lens SHA: `dd75db226dec92b4…` (full hashes in each run's `summary.json`)
  - Seed 2 lens SHA: `16607215bca17744…`
  - `Random` uses no lens (`lens_sha256: null`) by definition. Frozen lens unchanged after freeze (`lens_unchanged_since_freeze: true` on all runs).

## Main results — greedy return mean ± std across seeds (`n_seeds = 3`, sample std `ddof=1`, each seed value = mean of 5 greedy episodes)

| Arm (stationary) | 25k raw frames | 50k raw frames | 100k raw frames | 250k raw frames |
|---|---|---|---|---|
| **`GAR1_frozen`** | **-20.67 ± 0.58** (min -21.00, max -20.00) | **-20.33 ± 0.58** (min -21.00, max -20.00) | **-21.00 ± 0.00** (min -21.00, max -21.00) | **-21.00 ± 0.00** (min -21.00, max -21.00) |
| `Pure_RuleBook_RLS` | -21.00 ± 0.00 (min -21.00, max -21.00) | -21.00 ± 0.00 (min -21.00, max -21.00) | -21.00 ± 0.00 (min -21.00, max -21.00) | -20.67 ± 0.58 (min -21.00, max -20.00) |
| **`MFEC`** | **-18.07 ± 0.76** (min -18.60, max -17.20) | **-18.27 ± 2.21** (min -20.60, max -16.20) | **-19.27 ± 0.64** (min -20.00, max -18.80) | **-18.07 ± 2.16** (min -19.60, max -15.60) |
| **`Random`** | -20.40 ± 0.00 (min -20.40, max -20.40) | -20.40 ± 0.00 (min -20.40, max -20.40) | -20.40 ± 0.00 (min -20.40, max -20.40) | -20.40 ± 0.00 (min -20.40, max -20.40) |

### Per-seed greedy means at 100k and 250k (headline budgets)

| Budget | Arm | Seed 0 | Seed 1 | Seed 2 | GAR-1 minus this arm (per seed) |
|---|---|---|---|---|---|
| 100k | `GAR1_frozen` | -21.0 | -21.0 | -21.0 | — |
| 100k | `Random` | -20.4 | -20.4 | -20.4 | **[-0.6, -0.6, -0.6]** (GAR-1 worse on all 3) |
| 100k | `Pure_RuleBook_RLS` | -21.0 | -21.0 | -21.0 | **[0.0, 0.0, 0.0]** (exact tie on all 3) |
| 100k | `MFEC` | -18.8 | -19.0 | -20.0 | **[-2.2, -2.0, -1.0]** (GAR-1 worse on all 3) |
| 250k | `GAR1_frozen` | -21.0 | -21.0 | -21.0 | — |
| 250k | `Random` | -20.4 | -20.4 | -20.4 | **[-0.6, -0.6, -0.6]** (GAR-1 worse on all 3) |
| 250k | `Pure_RuleBook_RLS` | -21.0 | -21.0 | -20.0 | **[0.0, 0.0, -1.0]** (ties 2 seeds, worse on seed 2) |
| 250k | `MFEC` | -15.6 | -19.0 | -19.6 | **[-5.4, -2.0, -1.4]** (GAR-1 worse on all 3) |

CSV copy (tracked in git): [`h1_stationary_3seed_table.csv`](h1_stationary_3seed_table.csv).
Raw `run_id`s are listed in Section 2 of [`../../proposals/mfec_findings_and_future_research.md`](../../proposals/mfec_findings_and_future_research.md) and all `summary.json` files are in `results/<run_id>/`.

## Stationary Surprise false-alarm & compute telemetry (`GAR1_frozen`)

| Metric | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| Post-warm-up decisions | 62,507 | 62,506 | 62,504 |
| Surprise time % (target `< 2%`) | **0.253%** | **0.232%** | **0.912%** |
| Surprise openings | 4 | 3 | 10 |
| Chapter tags | 0 | 0 | 0 |
| Quiet Tidy-Up count | 44 | 51 | 50 |
| Total Tidy-Up wall time | 31.22 s (3.32% of train wall) | 33.40 s (4.66%) | 28.35 s (3.98%) |
| Peak GPU memory allocated | 398.1 MB | 398.1 MB | 398.1 MB |
| Memory size / LRU evictions | 20,000 / 36,935 | 20,000 / 34,720 | 20,000 / 17,674 |

All values above for tidy/VRAM/surprise from `summary.json` in each run folder; see `results/<run_id>/summary.json` for exact integers.

## H1 verdict and pre-registered kill rule

- **H1 pre-registered criterion (`Supported` requires GAR-1 > both `Random` and `Pure_RuleBook_RLS` at 100k and 250k): Falsified.**
  - GAR-1 loses to `Random` on **3/3 seeds** at both 100k and 250k (`-21.0` vs `-20.4`).
  - GAR-1 ties `Pure_RuleBook_RLS` on 3/3 seeds at 100k (`-21.0`) and on 2/3 seeds at 250k (losing on seed 2, `-21.0` vs `-20.0`).
  - GAR-1 also loses to `MFEC` on 3/3 seeds at both budgets (mean gap `-1.73` at 100k and `-2.93` at 250k).
- **Kill / stop rule — TRIGGERED:** per protocol Section 7 and `phase-c/pre_declaration.md`, **no optional-module ablation sweeps and no Maze (Phase D) or Mario (Phase E) sweeps are started** until representation / credit-assignment diagnosis is reported and the researcher decides next steps.
  - **Why the 4 `aba_switch` runs currently executing are not stopped:** they are the already-launched **core H2 twin comparison** (`GAR1_frozen` vs `no_surprise_no_consol` under pre-registered A→B→A UP↔DOWN swaps). They test a core given-architecture switch and directly inform plasticity/credit-assignment diagnosis; they do not add optional modules or start new environments.

## Negative & Null Results

- GAR-1 scores 0 points in all 15/15 greedy games at 100k and all 15/15 games at 250k (30/30 total at `-21.00` on every single episode).
- Adding the Rule Book (`Pure_RuleBook_RLS` vs Random) does not help Pong either (`-21.00` vs `-20.40` at 100k).
- `GAR1_fixed_beta` (`force_beta = 0.5`), `Pure_Scrapbook`, planning on, and other Priority-2 module ablations were **not run** — deliberately held back by the H1 kill rule and focus cutover.
- Stationary Surprise false-alarm control succeeded (`0.23%–0.91% < 2%`) but **did not translate into task performance**.

## Limitations

- Stationary H1 is 3 test seeds (`0, 1, 2`), not 5; test seeds `[3, 4]` remain unrun and, given 3/3 consistent floor behavior and the active kill rule, should not be spent until the researcher explicitly approves.
- MFEC cross-seed variability is non-trivial (`std 2.16` at 250k; seed 2 mean `-19.6` vs seed 0 `-15.6`), but MFEC beats GAR-1 on every individual seed at every budget here.
- Greedy evaluation is restricted to 5 fixed-seed episodes per budget (`7000..7004`); however, all seeds return `-21` (0–1 point scored), far from stochastic tie-breaking noise.
- `GAR1_frozen` seed 0 completed run folder is `phaseC_pong_GAR1_frozen_stationary_s0_r1` (`_r1`) because the first launch was aborted after ~7.9k frames / 0 checkpoints to move to a supervised service; that aborted folder carries `INVALID_REASON.txt` and is never counted.

## Future Work / Proposals

See [`../../proposals/mfec_findings_and_future_research.md`](../../proposals/mfec_findings_and_future_research.md) for the recorded MFEC finding and the three gated proposals (**P0** zero-frame offline checkpoint Q/action trace, **P1** pre-registered `Pure_Scrapbook` 1-step Bellman vs MFEC MC baseline on stationary seeds 0–2, and future variant ideas kept strictly off by default).
