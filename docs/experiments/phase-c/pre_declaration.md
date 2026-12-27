# Phase C Pre-Declaration — Week-1 Pong Main Comparisons (Option A)

**Written and committed BEFORE any Phase C test-seed run is launched.**

- **Authorization:** Researcher chose **Option A** (run Phase C as pre-registered with `gar1_v1_frozen.yaml`, agreed 2026-12-27 after reading `docs/experiments/phase-b/diagnosis_report.md`) and requested a live watchable dashboard showing agents playing Pong while experiments run.
- **Frozen config:** `configs/gar1_v1_frozen.yaml`
  - SHA-256: `8353b4c582b042088703ea63fe042bf191e5f134f9182365c55247a3fa897d3d`
  - Differences from `gar1_default.yaml` (frozen in Phase B, never edited after freeze): `referee.open_thresh: 9.51`, `policy.tau_close: 0.0302` (`close_thresh` stayed 1.4).
  - Every Phase C arm (`GAR1_*` and baselines alike) loads `configs/gar1_v1_frozen.yaml` via `--config configs/gar1_v1_frozen.yaml` plus its named `ARM_OVERRIDES` from `experiments/run_train.py`. Lens parameters in the frozen config are identical to default, so all lens-based arms share bit-identical frozen lenses per seed (enforced by `verify_lens_hashes` after each completed cell).
- **Default GAR-1 code:** `gar/core/` is untouched. Only logging/visualization hooks were added to `experiments/run_train.py` (writing PNGs and status JSON to `run_dir/live/` outside the timed `act/step/observe` interval; never touching agent state, RNG, or learning).

## Protocol (unchanged from pre-registered protocol & brief)

- **Test seeds:** `[0, 1, 2]` for the first wave (seeds `[3, 4]` may be added later only by an explicit researcher-approved extension wave).
- **Warm-up:** one shared 2,000-transition random-policy warm-up trajectory per seed generated from `PCG64(seed + 300000)` on fresh env resets and saved once to `results/shared_warmup/pong_seed{S}.npz` (replayed by all feature arms; SHA-256 recorded in `run_meta.json`).
- **Budgets:** **POST-WARM-UP** live raw environment frames `[25,000, 50,000, 100,000, 250,000]` (`frame_skip = 4` on Pong, so 250k raw frames ≈ 62,500 decision steps). Achieved raw frames and decision steps are logged alongside target budgets in every row of `eval_checkpoints.csv`.
- **Greedy evaluation:** at each checkpoint budget, `agent.snapshot_for_eval()` (`eval_mode=True`, ε=0, count bonus=0, zero learning, short-term traces reset per episode) runs **5 full greedy episodes** on separate persistent `eval_env` `WorkerClient` instances initialized at fixed eval seeds **`[7000, 7001, 7002, 7003, 7004]`** — identical across all arms and budgets.
- **Permutation used during greedy evaluation (declared before any Phase C run):**
  - `stationary` runs: identity permutation (`eval_perm_id = 0`).
  - `aba_switch` runs: greedy evaluation is performed under the **current active training permutation at that checkpoint** (`cur_perm` applied scorer-side to `eval_env` via `set_perm`), with an explicit `eval_perm_id` column (`0` = regime A, `1` = swapped regime B) in `eval_checkpoints.csv` and a matching label in the live dashboard.
  - Why, derived from config math *before* running: Switch 1 lands at total decision step `t1 ∈ [15000, 20000]` (including 2,000 warm-up decisions) ≈ **52k–72k post-warm-up raw frames** at skip 4, and Switch 2 at `t2 = t1 + [15000, 20000] ∈ [30000, 40000]` ≈ **112k–152k raw frames** (exact achieved raw frame positions vary slightly with early-break skip windows and are logged in `switch_log.csv`). Therefore at budgets:
    - **25k and 50k raw frames:** before Switch 1 → `eval_perm_id = 0` (baseline in regime A).
    - **100k raw frames:** inside regime B (`t1 < total_dec < t2` expected for nearly all draws; exact perm verified from `eval_perm_id` at runtime) → measures greedy performance **in the active swapped rule B** (true post-switch adaptation to B).
    - **250k raw frames:** after Switch 2 (`total_dec ≈ 64,500 >> 40,000`) → `eval_perm_id = 0` (measures recovery/retention of regime A after A→B).
  - Evaluating `aba_switch` under identity perm at 100k would measure cross-rule interference rather than post-switch rule-B performance; we caught and fixed this in runner code **before** any test-seed run and recorded it here explicitly.
- **Switch schedule (`aba_switch`):** scorer-only `SwitchSchedule` from `np.random.Generator(np.random.PCG64(seed + 100000))`; Switch 1 at total decision step (including 2,000 warm-up steps) `UniformInt[15000, 20000]` applying reduced-action swap `(2, 3)` (`UP ↔ DOWN`); Switch 2 at `t1 + UniformInt[15000, 20000]` restoring identity permutation (back to regime A). Ground-truth switch decision steps, raw frames, and `perm_id` are written to `switch_log.csv` and labeled "scorer-only (never given to agent)" on plots.

## Pre-declared arm priority and execution order (`experiments/run_phase_c.py`)

**Execution mode:** strictly sequential (`parallel = 1`, 16 GB RAM rule), each cell run in a fresh Python subprocess (`python -m experiments.run_train ...`) so failed runs are isolated and never overwritten. Matrix status written continuously to `results/phase_c/matrix_status.json`.

### Wave `stat_p1` — Priority-1 stationary interleaved by seed (runs FIRST)
For `seed` in `[0, 1, 2]`, run in this exact arm order to full 250k raw frames:
1. `GAR1_frozen`
2. `Pure_RuleBook_RLS` (`policy.use_memory: false`)
3. `Random`
4. `MFEC` (same frozen lens keys, capacity 20,000)
5. `no_surprise_no_consol` (`use_surprise_plasticity: false, use_chapter_tags: false, use_consolidation: false`)

Rationale for seed-major interleaving: we get complete, matched-`n_seeds` Priority-1 stationary comparisons (H1 and the pre-registered kill rule on GAR-1 vs Random and Pure_RuleBook_RLS at 100k/250k) much sooner than arm-major ordering, which would otherwise give complete curves for `GAR1_frozen` alone before any baseline.

### Wave `aba_p1` — Priority-1 A→B→A interleaved by seed (runs only if wall budget remains in this wave)
For `seed` in `[0, 1, 2]`, arm order: `GAR1_frozen`, `no_surprise_no_consol`, `Pure_RuleBook_RLS`, `MFEC`, `Random` on schedule `aba_switch` to 250k raw frames. (These are also Priority-1 arms; running `GAR1_frozen` and `no_surprise_no_consol` first per seed gives the H2 pair earliest.)

### Wave `stat_p2` — Priority-2 stationary (runs only if wall budget remains)
For `seed` in `[0, 1, 2]`, arms: `no_surprise_with_consol`, `Pure_Scrapbook`, `GAR1_no_consolidation`, `GAR1_fixed_beta` on `stationary`.

- **Wall-clock budget for this first Phase C launch:** `--wall-cap-min 225` (**3 hours 45 minutes**, inside the brief's ~4-hour compute cap, leaving ~15 minutes for clean shutdown, process reaping, and reporting). Per-cell hard cap: 45 minutes (a cell interrupted by cap is never deleted or marked completed; `last.ckpt.pt` is preserved, `INVALID_REASON.txt` explains cap interruption, and it can be resumed cleanly with `--resume` in a later wave). All unexecuted remaining cells are reported as `pending` — never silently dropped or simulated.

## Pre-registered verdicts & kill rules (not changed after seeing results)

- **H1 verdict** (`Supported` / `Mixed` / `Falsified`):
  - `Supported` if `GAR1_frozen` greedy mean return exceeds both `Random` and `Pure_RuleBook_RLS` at **both** 100k and 250k post-warm-up raw frames on stationary Pong.
  - Kill / stop rule: if GAR-1 core fails to beat **both** `Random` and `Pure_RuleBook_RLS` at **both** 100k and 250k (i.e., fails to beat Random AND fails to beat Pure_RuleBook_RLS per pre-registered protocol Section 7 wording: "fails to beat both Random and Pure_RuleBook_RLS" — we report the exact pairwise comparisons individually and apply the protocol's stop rule if GAR-1 beats neither of them at those budgets), STOP adding optional modules or starting Mario sweeps; diagnose and report first.
- **H2 verdict:** `GAR1_frozen` (Surprise ON) vs `no_surprise_no_consol` (Surprise OFF) on `aba_switch` post-switch greedy returns at matched budgets (100k active-regime-B greedy return, `eval_perm_id` verified, and 250k restored-regime-A greedy return — also reporting exact `eval_perm_id` mix at each budget so no cross-permutation average is ever presented unlabeled), alongside exact stationary Surprise time %, Surprise opening count, and chapter tags on `stat_p1` and `aba_p1`. If Surprise ON ≤ Surprise OFF on A→B→A or causes heavy false-alarm plasticity on stationary streams, report Surprise gating as **unhelpful** for that setting — **no threshold tweaking on test seeds**.
- **Fairness & reporting rules:** every table reports `n_seeds`, raw frame budget AND decision steps, mean, std, min–max, short config SHA-256, git commit, reward mode, and warm-up protocol note. Include `## Negative & Null Results` and `## Limitations`.

## Live watchable dashboard (researcher tool)

- Served by `python -m experiments.dashboard --serve --host 127.0.0.1 --port 8765` at **`http://localhost:8765`**.
- Reads **only** logged files under `results/`. Every second it refreshes:
  1. Real observed training frame (64×64 pixels upscaled 4×, no pixel overlays) with current action, live episode return, `s_fast`, Surprise mode badge, and clearly labeled scorer-only regime indicator (`scorer_perm_id`, never given to the agent).
  2. Real observed **greedy eval** frame (shown live during greedy checkpoint evaluations; clearly dimmed and labeled "eval idle — last saved frame" when no evaluation is running).
  3. Greedy checkpoint table and greedy curves across seeds (mean ± std, exact `n_seeds`), `s_fast` trace with Surprise spans and scorer-only switch markers, training episode returns, and the Phase C matrix cell board (click any row to inspect that run).
