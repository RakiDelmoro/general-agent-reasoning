# Finding Record & Future Research Proposals — MFEC as a Non-Backprop Episodic Value/Policy Module

**Status:** Preserved research finding + **proposals only** (nothing here modifies GAR-1 default, `gar/core/`, or frozen configs).
**Recorded:** 2026-12-27, after completing all 12 stationary H1 test runs (`n_seeds = 3`, test seeds `[0, 1, 2]`).
**Companion formal report:** [`../experiments/phase-c/h1_stationary_report.md`](../experiments/phase-c/h1_stationary_report.md).

---

## 1. Why MFEC is a valuable finding, not just a failed comparison

Three facts together make MFEC our single most informative reference point so far:

1. **Closed-form, non-backprop pixel features CAN support non-trivial Pong play — without a world model.**
   On the **exact bit-identical frozen sensory lens keys `k_t`** (`lens_sha256` unique count = 1 per seed across `GAR1_frozen`, `Pure_RuleBook_RLS`, and `MFEC`, verified in Section 2), MFEC reaches 3-seed mean greedy returns of `-18.07` (25k), `-18.27` (50k), `-19.27` (100k), and `-18.07` (250k) post-warm-up raw frames. Individual eval episodes reach **-8.0 (13 points scored in one game)** and `-13.0` (8 points scored).
   By contrast, `GAR1_frozen` scores **`-21.00` on all 3 seeds at both 100k and 250k** — 0 points scored across **30 out of 30** greedy evaluation games at 100k and 250k, and loses to `Random` (`-20.40`) by **`-0.60` on every single seed** at both budgets.

2. **This falsifies H1 and triggers the pre-registered Phase C kill rule cleanly.**
   - `GAR1_frozen` fails to beat both `Random` and `Pure_RuleBook_RLS` at 100k and 250k.
   - Per `docs/protocols/protocol_gar1_pixels_v1.md` §7 and `docs/experiments/phase-c/pre_declaration.md`, we **stop adding optional modules and do not start Maze/Mario sweeps**. Diagnosis and honest reporting to the researcher come first.
   - The only runs intentionally left running are the **four already-started core H2 `aba_switch` runs** (`GAR1_frozen` vs `no_surprise_no_consol` on test seeds 0 and 1). Those test the given architecture's Surprise switch (a core hypothesis, not adding an optional module), are not Mario or module sweeps, and directly inform credit-assignment/plasticity diagnosis.

3. **MFEC's advantage exists during training behavior too — not just at greedy test time.**
   Logged `episodes.csv` training returns (with 5% random exploration on both arms):

   | Arm | Seed | n training episodes | First-quarter mean return | Last-quarter mean return | Best single training episode | Best-5% mean |
   |---|---|---|---|---|---|---|
   | `GAR1_frozen` | 0 | 71 | -20.94 | -20.59 | -18.0 (3 pts) | -18.33 |
   | `GAR1_frozen` | 1 | 74 | -20.89 | -20.78 | -19.0 (2 pts) | -19.00 |
   | `GAR1_frozen` | 2 | 77 | -20.84 | -20.89 | -19.0 (2 pts) | -19.33 |
   | `MFEC` | 0 | 45 | -18.18 | -19.45 | -14.0 (7 pts) | -15.00 |
   | `MFEC` | 1 | 39 | -17.78 | -16.11 | -13.0 (8 pts) | -13.00 |
   | `MFEC` | 2 | 44 | -20.18 | -19.36 | -14.0 (7 pts) | -16.00 |

   MFEC's *behavior policy* visits states with markedly better point outcomes during ordinary training (`-17.8` vs `-20.9` early-episode mean on seed 1), and its greedy policy then exploits its higher-quality episodic table.

---

## 2. Verified provenance & fairness checks behind the MFEC finding

- **Frozen config file:** `configs/gar1_v1_frozen.yaml`, SHA-256 `8353b4c582b042088703ea63fe042bf191e5f134f9182365c55247a3fa897d3d` (`open_thresh = 9.51`, `close_thresh = 1.4`, `tau_close = 0.0302`, all other defaults from `gar1_default.yaml`).
- **Core immutability across runs:** the 12 stationary runs were executed across three git commits (`039c8de2c6`, `5075624e2d`, `84f942f8f8`); `git diff` on `gar/core` and `configs/gar1_v1_frozen.yaml` between them is **empty**. All runs have `git_dirty_at_start = false` in `run_meta.json`.
- **Bit-identical lens per seed (GAR1 / Pure Rule Book / MFEC):**
  - Seed 0: `b35f546533b33600c8b4380de033d02fe7da5af0ccb81885a73929249b038586` (shared warm-up SHA unique count = 1).
  - Seed 1: `dd75db226dec92b4…` (unique lens SHA count = 1).
  - Seed 2: `16607215bca17744…` (unique lens SHA count = 1).
- **Summary table CSV:** `docs/experiments/phase-c/h1_stationary_3seed_table.csv`.
- **Raw run directories (git-ignored, in `results/`):**
  - Seed 0: `phaseC_pong_GAR1_frozen_stationary_s0_r1`, `phaseC_pong_Pure_RuleBook_RLS_stationary_s0`, `phaseC_pong_MFEC_stationary_s0`, `phaseC_pong_Random_stationary_s0` (plus `phaseC_pong_no_surprise_no_consol_stationary_s0`; earlier `..._s0` without `_r1` carries `INVALID_REASON.txt` and is never used).
  - Seed 1: `phaseC_pong_{GAR1_frozen,Pure_RuleBook_RLS,MFEC,Random}_stationary_s1`.
  - Seed 2: `phaseC_pong_{GAR1_frozen,Pure_RuleBook_RLS,MFEC,Random}_stationary_s2`.

---

## 3. Concrete mechanistic clues from existing logs (hypotheses, not proven causes)

1. **Blaming `beta` (Rule-Book-vs-memory trust blend) alone is NOT sufficient.**
   From `metrics_steps.jsonl` (`beta < 0.1` = ≥90% Rule Book weight, `beta > 0.9` = ≥90% Scrapbook weight):
   - Seed 0: 47.0% Rule-Book-dominated, 31.2% memory-dominated (median `beta` = 0.17) → greedy `-21`.
   - Seed 1: 40.3% Rule-Book-dominated, 36.1% memory-dominated (median `beta` = 0.39) → greedy `-21`.
   - **Seed 2: only 24.4% Rule-Book-dominated and 58.9% memory-dominated (`beta > 0.9`; median `beta` = 1.0000) — yet `GAR1_frozen` still gets `-21.00` on all 15 greedy eval episodes at 100k and 250k!**
   On seed 2, well over half of training happened under near-pure Scrapbook memory policy, and greedy trust blend frequently puts ~100% weight on `q_mem`. **Yet it never scored a single point in 30 eval games at 100k/250k.** That shifts suspicion from "the Rule Book is diluting good memory" toward **what is inside `q_mem` itself** — specifically:
   - **1-step Bellman targets vs episode Monte Carlo returns:** GAR-1's Scrapbook updates `Q` with `r_t + γ·v_next_max` every step, where `v_next_max` comes from the blended/policy value chain and rewards are ~0 on >99% of steps. MFEC writes averaged **full-episode discounted Monte Carlo returns** directly into `(k_t, a_t)` notes at episode end — instantly assigning discounted credit to every decision in the episode with no multi-step bootstrapping chain.
   - **Staleness and interference in 1-step online Q:** early low-value Q targets propagate slowly and merge averaging mixes heterogeneous outcomes within `merge_dist = 0.002`.
2. **MFEC's neutral `0.0` prior on uncovered actions is an implicit optimism bonus.**
   In Pong most stored values for known actions are negative (`-2` to `-8`). MFEC assigns `0.0` to actions with no stored notes for a key, making **unfamiliar action choices look better than known losing ones**. GAR-1 fills uncovered actions with `q_rb` and also adds a small count bonus `eta / sqrt(N_soft + 1)` (`eta = 0.05`). Whether action entropy or per-action coverage differs systematically can be measured from saved checkpoints offline without running new frames.
3. **Surprise plasticity is quiet on stationary streams — and therefore cannot be the cause of H1's failure.**
   With frozen `open_thresh = 9.51`, `GAR1_frozen` stationary Surprise time is **0.253% (s0), 0.232% (s1), 0.912% (s2)** — all well under 2%, with 0 chapter tags. `no_surprise_no_consol` on seed 0 also scores near floor (`-21, -21, -21, -20`). So stationary H1 failure is **not** caused by false-alarm plasticity overwriting good weights.

---

## 4. Prioritized proposals for future experiments (AWAITING RESEARCHER APPROVAL)

Nothing below has been launched or added to default GAR-1. Ordered by information gained per unit compute, under the H1 kill-rule constraint ("diagnose representation / credit assignment and report honestly first").

### Proposal P0 — Zero-new-frames offline checkpoint & trace analysis (no training runs; ~5–10 min compute)
Use already-saved `ckpt_100000.pt` / `ckpt_250000.pt` snapshots of `GAR1_frozen` (seeds 0–2) and run read-only greedy episodes on an eval environment, logging **per-action `q_mem`, `q_rb`, `beta`, `q_blend`, `d1`, and chosen actions** on identical frames:
- Tests directly: during greedy play, are `q_mem` values for the right action lower than wrong actions (wrong ranking), or flat/collapsed (no value separation), or is `q_rb` overriding `q_mem` on key frames?
- Tests action distribution in greedy vs training: does `GAR1` collapse onto `NOOP`/`FIRE` or move in repetitive cycles compared with `MFEC`? (MFEC checkpoints don't store per-frame Q snapshots by default, so re-run MFEC snapshots only if needed — labeled separately.)
- **Cost:** zero new training, zero new pre-registered endpoints touched; outputs a diagnostic table + action-heat timeline in `docs/experiments/phase-c/diagnosis_q_trace.md`.

### Proposal P1 — Pre-registered `Pure_Scrapbook` baseline on stationary seeds 0–2 (~50–60 min total)
`Pure_Scrapbook` is already a pre-registered Section 6 baseline (`model.use_rulebook: false`, `policy.force_beta: 1.0`, `referee.use_surprise_plasticity: false`, `use_chapter_tags: false`, `use_consolidation: false`) — it **subtracts** the Rule Book and blending rather than adding optional modules. It was deferred in the cutover and is listed in Phase C's `stat_p2` wave.
- **Scientific question:** compare `Pure_Scrapbook` (pure 1-step Bellman Scrapbook, 100% memory policy) directly against `MFEC` (pure memory policy, episode-end MC returns) on **bit-identical `k_t` keys and the same 20,000-note cap**.
  - If `Pure_Scrapbook` also stays near `-21` while `MFEC` sits near `-18`: the decisive culprit is **the value-learning rule (1-step Bellman vs Monte Carlo returns) / note-write merge policy**, not the Rule Book or trust blending.
  - If `Pure_Scrapbook` approaches `MFEC`: the failure comes from interactions when Rule Book / `beta` are active over long horizons.

### Proposal P2 — Default-OFF named variant isolating Monte Carlo vs n-step value targets (only if P1 confirms target-rule bottleneck)
Would require a new explicit variant file `configs/gar1_variant_mc_scrapbook.yaml` behind an off-by-default switch (never touching `gar1_default.yaml` or `gar1_v1_frozen.yaml`), holding everything else fixed and running validation seeds first, then fresh test protocol only with researcher approval and versioned protocol note. Not proposed for execution now.

### Proposal P3 — Architectural connection outside GAR-1: MFEC as a non-backprop value/policy module in OaK-style hierarchies (conceptual / long-term research track)
Recorded at researcher request as a cross-architecture insight (not a GAR-1 change):
- **OaK (Sutton, RLC 2025) placement:** MFEC directly implements the **main-task value function and policy module** (non-parametric $Q$ table + greedy/epsilon policy) and, generalized to store multiple **cumulants** (running averages of discounted reward *and* discounted feature attainments per note), can implement **per-subproblem sub-value functions (GVFs) and subproblem policies** for reward-respecting feature-attainment subproblems.
- **Crucial off-policy caveat:** classic MFEC stores returns generated by its *own* $\varepsilon$-greedy behavior. For OaK sub-value functions defined for a target policy $\pi_o$, unbiased episodic averaging requires collecting episodes **under that subproblem's behavior policy** (per-option episodic trajectories flushed on option termination), otherwise estimates are biased toward the behavior mixture.
- **Boundary in OaK:** vanilla MFEC stores no `k_next` or duration, so it is **not** a transition model ("Knowledge" of options in OaK's sense); option models require storing option-segment outcomes `(k_start, o, R, k_end, τ)`. Nor does MFEC generate features — it uses fixed `k_t`. This OaK track is kept separate from the GAR-1 milestone and documented here so future proposals can reference it explicitly.

---

## 5. Decision requested from researcher

1. Let the **four already-running `aba_switch` H2 core runs** finish (~65–75 min remaining from 2026-12-27 session check), after which we compile the full Phase C H2 verdict (Surprise ON vs OFF under actual UP↔DOWN swaps).
2. Under the triggered H1 kill rule, **do not launch optional-module ablations, Maze, or Mario**.
3. Approve **P0 (offline checkpoint Q/action trace, zero new frames)** and/or **P1 (`Pure_Scrapbook` baseline on stationary seeds 0–2)** as the credit-assignment diagnosis.
