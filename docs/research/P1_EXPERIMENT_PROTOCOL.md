# P1 Experiment Protocol — Perception (Pre-registered)

**Status:** Stage 0 pre-registration, committed **before any P1 dataset collection or probe training** (2026-12-28).

**Goal retained:** raw visual stream, online learning, strictly non-backpropagation, and sample efficiency. Milestone P1 investigates only the **perception** question: *can GAR turn raw observations into compact representations that preserve information needed to understand situations, predict environmental changes, and support later online learning?*

**Non-bypass statement:** Existing GAR-1 baseline results (Phase C H1 falsified, H2 not supported) and kill rules are **preserved unchanged**. Nothing in P1 edits `gar/core/`, `configs/gar1_*.yaml`, or claims GAR-1 succeeded. No GAR-1 optional-module sweeps, Maze benchmark sweeps, or Mario runs are authorized by this protocol.

## 0. Core distinction: one-stream online agent life vs external offline yardsticks

An online agent never receives "training episodes", "validation play", or labeled test sets. It lives **one unbroken causal stream of experience** `(o_t, a_t, r_t, o_{t+1}, terminated, truncated)` produced by its own interaction with Pong. Two completely separate concepts are kept strictly apart in P1:

1. **Offline perception audit (P1.1–P1.5) — external yardstick only:**
   - Recorded episodes of real raw streams are split by whole episode (`Train` 60, `Validation` 16, `Test` 36 held-out) **solely to fit and score our external measuring instruments (the ridge probe models and nuisance-robustness evaluators)** so a probe cannot memorize answers it was fit on.
   - The encoder/perception module never sees labels, rewards, or actions. Its parameters fit **only on observations** (for the Sensory Lens, on observations from the `Train` episodes of this offline dataset, purely to establish a fixed lens without touching held-out audit data).
   - When we report P1.1–P1.5 numbers, we are reporting how well our external yardsticks can decode game state from a representation — not how an online agent learns. Offline audit results are never claimed to be online learning performance.

2. **Online one-stream experience learning (P1.6 and all live Pong agent runs):**
   - Each run is a **single causal interaction loop on a fresh Pong instance**: the agent takes an action, observes `(rgb_64, reward, terminated, truncated)` plus next raw stream frame, updates its own memory/model online (except during frozen eval snapshots), and continues living that same stream. There are **no dataset splits in the agent's experience**.
   - **Warm-up is lived experience, not a dataset:** any filter-bank initialization fits **only on the first 2,000 decision steps of experience** (from `run_shared_warmup`: identical 2,000 recorded random-action transitions for a given seed across arms so every arm starts with bit-identical experience and lens hashes can be verified equal). After those 2,000 steps the lens freezes permanently, and all subsequent learning happens online as the model interacts.
   - **Learning vs testing in one stream:** "learning" is the model updating itself from its ongoing stream (`eval_mode = False`). "Testing" is taking a deep-copied snapshot `snapshot_for_eval()` with `eval_mode = True` — `eps = 0`, no count bonus, **zero** RLS/memory/value writes, traces reset per episode — and running 5 full greedy episodes on **separate persistent eval workers** initialized at fixed seeds `[7000, 7001, 7002, 7003, 7004]`. The training stream is never disturbed and never sees ground-truth labels or switch timestamps.

### Mandatory live visualization for online Pong runs
Whenever a model plays Pong online (any MFEC online arm in P1.6, or any subsequent closed-loop experiment), we deliver a live watchable browser dashboard (`experiments/p1/live_visualizer.py`, localhost HTTP, reading **only** files written to the run directory — never simulated arrays):
- **Live learner view** showing the **actual current 64×64 observation frame** (upscaled crisp nearest-neighbor; annotation drawn by HTML overlay only, never modifying pixels fed to the agent) with clear `OURS (right)` and `CPU (left)` paddle markers and an action indicator showing the action just chosen (`NOOP`, `FIRE`, `UP`, `DOWN`).
- **Frozen greedy eval view** side by side showing the latest evaluation episode's observed frames and per-episode greedy returns, clearly labeled "eval copy, not learning".
- Live scalar curves from logged CSV/JSONL only: greedy return vs post-warm-up raw frames, training episode return, action histogram, memory note count, throughput, and wall-clock elapsed time.
- Saved real observed-frame contact sheets at every budget checkpoint (small PNGs in `docs/research/figures/`) so matches can be inspected or replayed offline after the run ends, and recorded real per-step action/frame sequences for the first N frames of each eval episode.

---

## 1. Hypotheses H1–H6, primary metrics, comparisons, and acceptance criteria

All primary comparisons are **paired on identical held-out test observations / transitions** from the same held-out test episodes. Position errors are measured in **64×64 observation pixel units** (`x ∈ [0, 63]`, `y ∈ [0, 63]`).

### Physically grounded non-inferiority margin (pre-declared)

From Stage 0 measurements on the exact `FrameSkipWrapper` 64×64 pipeline:
- Paddle vertical thickness in `o_t` is **~5 pixels** (`5 px` contiguous bright run, ~16 native px × `64/210`).
- Ball blob size at 64×64 is **~1.5 × 1.5 px** (native sprite 2×4 px downsampled).
- Typical ball displacement per 4-frame decision interval is **~1.6 px horizontally and up to ~2.4 px vertically** in 64×64 units.

We therefore pre-declare **position MAE non-inferiority margin `τ_pos = 2.0` pixels (64×64 units)** — roughly 0.4 paddle heights and slightly above one decision-step of ball motion. A method is *non-inferior* on a position target if its paired mean MAE difference relative to the reference is **≤ `τ_pos = 2.0` px** (or ≤ `10%` relative MAE where explicitly stated as a relative-margin check). **Verdict logic for interval straddling:** if a 95% episode-level bootstrap CI for the paired MAE difference straddles the margin boundary (e.g. contains both `0` and `τ_pos`), the verdict is **"Inconclusive / trade-off (CI crosses tolerance)"** — we report the effect size and CI and do **not** force a pass/fail label. Thresholds below are never edited after seeing test results.

### H1 — Information preservation (P1.1)
**Question:** Does the existing GAR Sensory Lens produce a lower-dimensional representation than a raw downsampled pixel representation while preserving information needed to estimate current-state variables?

- **Methods compared (identical observations):**
  - `A_16` (Raw Pixels): 16×16 average-pooled gray = **256-d** (dimension-matched baseline).
  - `A_32` (Raw Pixels): 32×32 average-pooled gray = **1024-d** (higher-dimension raw reference).
  - `B_f` (Existing Lens single-frame `f_tilde`): **256-d** (stock `SensoryLens.f_tilde`).
  - `B_z` (Existing Lens `z_t = [f_tilde, Δf]`): **512-d** (reported as separate secondary variant — **not** mixed with H1 single-frame conclusions because `z_t` contains temporal `Δf`; it is still evaluated in P1.1 with its temporal nature explicitly labeled).
  - `B_k` (`k_t`, unit-normalized `z_t`, **512-d**): secondary lookup-key reference.
  - `Oracle-state` (diagnostic only): ground-truth state vector — reported only where non-trivial (for P1.1 current position of itself, oracle error is trivially 0 and marked as trivial identity upper bound; meaningful oracle state for P1.5 prediction).
- **Primary state variables (P1.1, single-frame visible):**
  1. `ball_y` (regression MAE & RMSE — `y` vertical position; also `ball_x` regression MAE & RMSE),
  2. `our_paddle_y` (regression MAE & RMSE),
  3. `cpu_paddle_y` (regression MAE & RMSE),
  4. `separation_y = |ball_y − our_paddle_y|` (spatial relationship MAE),
  5. `ball_present` (binary ball in-play vs serve-pause classification — accuracy & macro-F1 on **all** test frames). Ball position regression is evaluated **only on frames where `ball_present == True`** (ball visible on screen).
- **Evaluation models (common protocol, capacity reported):** closed-form linear ridge (`λ` chosen on validation from `{0.01, 0.1, 1, 10} × N_train`) and closed-form random-ReLU-feature ridge nonlinear probe (`H_probe = 512` fixed hidden units for all representations in primary comparison → identical output-head parameter counts, plus `λ` selected on validation; secondary `H_probe = 128` also reported for capacity sensitivity).
- **Primary metric & comparison:**
  - Primary: **position MAE on `{ball_x, ball_y}` and `{our_paddle_y, cpu_paddle_y}`** (mean of per-target MAEs reported alongside each individual target) using the **linear probe** (tests directly accessible information) with **nonlinear probe** as co-primary supporting evidence.
- **Pre-declared acceptance criteria:**
  - **H1 Supported** if `B_f` (256-d) simultaneously satisfies:
    1. **Dimension reduction vs raw reference:** `state_dim(B_f) = 256 < state_dim(A_32) = 1024` (4× reduction), and `B_f` ball & paddle MAEs are **non-inferior to `A_32`** with paired 95% episode-bootstrap CIs for `MAE(B_f) − MAE(A_32)` entirely **below `τ_pos = 2.0` px**; AND
    2. `B_f` is not significantly worse than dimension-matched `A_16` beyond `τ_pos` (upper bound of paired 95% CI for `MAE(B_f) − MAE(A_16)` < `2.0` px).
  - **H1 Partially supported / trade-off** if dimensionality drops and `B_f` beats `A_16` or `A_32` on some position targets but fails non-inferiority on others (report exact per-target deltas and CIs, and which properties — e.g. fine ball x vs paddle y — are lost).
  - **H1 Falsified** if `B_f` exceeds `A_16` error by more than `τ_pos` with CI entirely above `τ_pos` on primary position targets (i.e. loses more location information than simply averaging 4×4 pixels).
  - **H1 Inconclusive** if CIs straddle tolerance boundaries.

### H2 — Spatial organization (P1.2, Stage 2 only after P1.1 validated)
**Question:** Does retaining/altering spatial organization of sensory features improve preservation of location-dependent information?

- **Methods (all computed on identical observations, same frozen `F` for C variants as `B_f` in P1.1):**
  - `A_16` (256-d raw pixels), `A_32` (1024-d raw pixels) — same references.
  - `B_f` (256-d stock overlapping 4×4 pooled `f_tilde`).
  - `C_2x2` (**64-d** aggressive spatial pooling).
  - `C_4x4_disjoint` (**256-d non-overlapping** spatial bins on the 15×15 patch grid with fixed index partitions `[0:4], [4:8], [8:11], [11:15]` — dimension-identical to `B_f`, zero shared patches between bins, standardized & clipped with its own train-set `mu, sigma`).
  - `C_8x8` (**1024-d finer** spatial bins, dimension-matched to `A_32`).
- **Primary metrics:** linear & nonlinear probe MAE on `ball_x, ball_y` and `our_paddle_y`, plus `separation_y` MAE and relative separation error (`mean |pred_sep − true_sep| / mean(true_sep)` reported without threshold forcing).
- **Pre-declared acceptance criteria:**
  - **H2 Supported** if at least one `C` variant **significantly reduces MAE** on both horizontal and vertical ball localization (or ball x/y + our paddle y) compared with `B_f` at matched dimension (`C_4x4_disjoint` vs `B_f` is the cleanest 256-vs-256 primary contrast; `C_8x8` vs `A_32` tests whether finer filter pooling beats raw pixels at 1024-d), **and** dimension-matched comparison improves without trading >`τ_pos` degradation on another primary position target (paired episode-level 95% CI for improvement excludes `0`).
  - Also report where `C_2x2` (64-d) drops error or causes expected coarse-blur loss — excessive pooling is explicitly allowed to fail without penalty to experimental honesty.
  - **Mixed / Null / Falsified** reported straightforwardly if differences have CIs containing 0 or are negative. Note: because `B_f` *already* contains 4×4 spatial bin structure (unlike a global-pooled filter vector), H2 is testing whether **changing grid resolution/disjointness** beats GAR's specific overlapping 4×4 grid — it is NOT assuming B lacks spatial layout. A "no improvement" result here means GAR's stock pooling is already at least as good as these simple grid changes.

#### P1.2 Pre-declaration Addendum (written 2026-12-28 after P1.1 results, BEFORE any P1.2 C features are computed or Test is touched)

1. **What changed since P1.1 and test-set transparency:**
   - P1.1 measured `A_16`, `A_32`, `B_f` on the 36 held-out Test episodes. Those baseline test scores are therefore already known and published. **No C variant has ever been evaluated on Test.**
   - Candidate fitting and selection for C variants (`mu_c`, `sigma_c` normalization, probe `lambda_rel`, k-NN `k`) use **Train and Validation only**. `evaluate-test` for P1.2 refuses to run until the frozen P1.2 config and selected probe weights are committed **and pushed to `origin main`** (verified by `git ls-remote origin main` matching local `HEAD`), with a clean working tree. Each P1.2 method is then evaluated **once** on the same 36 Test episodes.
   - Baselines `A_16`, `A_32`, `B_f` are re-evaluated in the same pipeline for exact paired bootstrap resampling, and we assert their test MAEs match P1.1's saved `test_metrics.json` values to `< 1e-5` (pipeline identity check).
2. **Exact feature definitions (all C variants share the identical frozen `F` as P1.1 `B_f`):**
   - Lens refit on the first `2,000` Train transitions via stock `SensoryLens.freeze_from_grays` and asserted `lens_sha256 == P1.1's lens_sha256` (`effe24b2…`).
   - Unpooled response maps `resp` `[B, 16, 15, 15]` computed by the exact line `einsum("fd,bnd->bfn", F, p_hat).view(B, 16, 15, 15)` from `gar/core/lens.py`, using `gray_float = rgb_to_gray(rgb_u8)` and stock `patch_contrast_norm(gray_float)`.
   - Non-overlapping bin edges `edges = np.round(np.linspace(0, 15, k + 1)).astype(int)` (round-half-to-even; for `k=4` edges `[0,4,8,11,15]` yield **exactly** the pre-registered slices `[(0,4),(4,8),(8,11),(11,15)]`; for `k=2` edges `[0,8,15]`; for `k=8` edges `[0,2,4,6,8,9,11,13,15]`). Each bin value is the **simple arithmetic mean** of `resp` over its row-bin × col-bin rectangle (`[B, 16, k, k]` flattened to `16*k*k` dims).
   - Standardization & clip: `clamp((x - mu_train) / (sigma_train + 1e-4), -5.0, +5.0)` with `mu_train`, `sigma_train` (population std over all Train frames) computed per feature element on **Train only** (`5.0` = `lens.freeze_clip`). `B_f` remains stock `lens.f_tilde` (which uses lens's internal 2,000-warm-up `mu_f, sigma_f`), unchanged.
3. **Pre-declared methods and dimension table:**
   - Baselines: `A_16` (256), `A_32` (1024), `B_f` (256).
   - C variants: `C_2x2` (64-d coarse pooling, expected to lose fine detail — reported without forcing pass/fail), `C_4x4_disjoint` (256-d, dimension-identical primary contrast vs `B_f`), `C_8x8` (1024-d, dimension-matched to `A_32`).
4. **Probes and targets:**
   - Primary probes (determine H2 verdict): `linear` and `rff_512` (`ClosedFormRidgeProbe`, `RFF_SEED = 20261228`, `LAMBDA_GRID = (1e-4, 1e-3, 0.01, 0.1, 1.0, 10.0)` with `alpha = lambda_rel * N_train`, fitted on Train only, selected by lowest Validation MAE — identical to P1.1). Capacity sensitivity `rff_128` also reported.
   - Secondary non-backprop diagnostic probe (never overrides H2 verdict): **`knn_cos`** — cosine distance `d = 1 − cos(x_q, x_i)` on L2-normalized raw state vectors, uniform-weight average of `k` nearest Train vectors' targets; `k` selected on Validation from `{10, 50, 200}` by minimizing mean Validation MAE across `ball_x, ball_y, our_paddle_y`. Fits MFEC's "retrieve similar past states" reading style without backpropagation.
   - Targets & masks (identical to P1.1 `make_targets` and `target_mask`): primary positions `ball_x` and `ball_y` (evaluated on `ball_present == True`), `our_paddle_y` (all frames); also `cpu_paddle_y` and `separation_y = |ball_y_64 - our_paddle_y_64|` (`ball_present` frames), and relative separation error `mean(|pred_sep - true_sep|) / mean(true_sep)` on Test. `ball_present` classification accuracy and macro-F1 reported. R², RMSE, NRMSE reported with Train-only target std/mean.
5. **Operational H2 decision rule (removing wording ambiguity above before seeing P1.2 results):**
   - Primary contrasts on `linear` and `rff_512` independently, with paired 95% episode-cluster bootstrap CIs (10,000 resamples over whole episodes, `seed = 20261228`):
     - For any `C` candidate `c`, probe `p`, and target `t ∈ {ball_x, ball_y, our_paddle_y}`, let `[lo_t, hi_t]` be the 95% CI of `D_t = MAE(c, t) − MAE(B_f, t)`, and `[lo_mean, hi_mean]` the 95% CI of `D_mean = mean(D_ball_x, D_ball_y, D_our_paddle_y)`. Define:
     - `better_x := (hi_ball_x < 0)`, `better_y := (hi_ball_y < 0)`
     - `noninferior_paddle := (hi_our_paddle_y < tau_pos)` where `tau_pos = 2.0` px
     - `worse_ball := (lo_ball_x > tau_pos) or (lo_ball_y > tau_pos)` (significantly worse on a ball axis by more than `tau_pos`)
   - **Per-probe `C_4x4_disjoint` vs `B_f` label:**
     - `Supported` iff `better_x and better_y and noninferior_paddle`.
     - `Mixed` iff not `Supported`, and `(better_x or better_y)`, and `not worse_ball`.
     - `Null` iff neither `better_x` nor `better_y`, and `noninferior_paddle`, and `lo_mean <= 0`.
     - `Not supported` otherwise.
   - **Overall H2 verdict** (primary probes `linear` and `rff_512`):
     - `Supported` iff `C_4x4_disjoint` is `Supported` on **both** `linear` and `rff_512`.
     - `Mixed` iff not overall `Supported` and either:
       (i) `C_4x4_disjoint` is `Supported` or `Mixed` on at least one primary probe and neither primary probe labels it `Not supported`; OR
       (ii) `C_8x8` satisfies `better_x and better_y` vs `B_f` on both primary probes and `hi_our_paddle_y < tau_pos` on `C_8x8` vs `B_f` on both primary probes (finer bins help via extra spatial resolution at 1024-d even if 256-d disjoint 4×4 alone does not).
     - `Falsified` iff neither `Supported` nor `Mixed`, and every C variant (`C_2x2, C_4x4_disjoint, C_8x8`) has `lo_mean > 0` vs `B_f` on `linear` (all C variants significantly worsen mean primary position MAE).
     - `Null` otherwise (implemented verbatim in pure function `compute_h2_verdict` and unit-tested on synthetic CI cases).
   - Secondary question reported without threshold forcing: `C_8x8` vs `A_32` at matched 1024-d (does finer sensory spatial binning match or beat raw 32×32 pixels?), and k-NN probe behavior across all methods.

### H3 — Temporal information (P1.3, Stage 3)
**Question:** Does observation history help estimate dynamic properties (velocity/direction) better than a single observation?

- **Base representation:** chosen from **validation** P1.1/P1.2 results only by pre-declared rule: lowest validation combined rank (average of per-target validation MAE ranks across `ball_x, ball_y, our_paddle_y` for linear and nonlinear probes averaged) among `{A_16, B_f, best C variant}`. Selection is frozen in a config hash before P1.3 test evaluation.
- **Methods compared on identical test frames with `step_in_episode >= 3` and `vel_valid == True`:**
  - Single-frame baseline `S_1`: `s(o_t)` alone.
  - `D_concat_2`: `concat(s_{t-1}, s_t)` (`2 · d_base`).
  - `D_concat_4`: `concat(s_{t-3}, ..., s_t)` (`4 · d_base`).
  - `D_delta_4`: `concat(s_t, Δs_t, Δs_{t-1}, Δs_{t-2})` where `Δs_j = s_j − s_{j-1}` (`4 · d_base`).
- **Velocity target definition (causal, never future frame):**
  - At observation `o_t` (`i` in episode with `step_in_episode = i_ep >= 1`), causal incoming velocity is displacement **up to `o_t`**: `vx_t = (x_t − x_{t-1})` in 64×64 px per 4-frame interval, `vy_t = (y_t − y_{t-1})`.
  - Validity mask `vel_valid`: `step_in_episode >= 1`, `ball_present[i-1] and ball_present[i]` both True, and `|Δx_64| <= 10`, `|Δy_64| <= 10` (anti-glitch bound; measured true max in-play displacement is ~1.6 px x, ~2.44 px y on normal play and pre-registered sanity max 10 px — all genuine speeds included). Verified unit test asserts label builder only reads positions at `<= i` for `vx_t, vy_t` (no `i+1` future leakage).
- **Primary metrics:**
  1. **Horizontal direction accuracy**: binary classification of `sign(vx_t)` (`>0` vs `<0` on `|vx_t| > 1e-6` — frames with `vx == 0` excluded from direction accuracy and reported as fraction) via logistic-free closed-form least-squares classifier (ridge on targets `{-1, +1}`, predict sign of score; identical closed-form family as probes, zero gradient descent) + macro-F1.
  2. **Vertical direction accuracy**: `sign(vy_t)` (`>0` vs `<0` on `|vy_t| > 1e-6`) classification accuracy.
  3. **Velocity estimation MAE** on `vx_t` and `vy_t` (64×64 px per interval), normalized by train velocity std for comparability.
  4. **Velocity direction quadrant classification:** 4-way classification of `{vx>0,vy>0}, {vx>0,vy<0}, {vx<0,vy>0}, {vx<0,vy<0}` accuracy (both 25% uniform chance and the measured majority-class baseline reported alongside). Collision-prediction and trajectory prediction accuracy with action conditioning are evaluated in P1.5.
- **Pre-declared acceptance criteria (compared on identical frames and identical probe `λ` grid, with capacity check):**
  - Capacity control: concatenating `k` frames multiplies input dimension (`d` vs `k·d`). We therefore (a) hold nonlinear probe hidden width fixed at `H_probe = 512` for all history lengths so the nonlinear output head has identical parameter count and report linear probe parameter counts explicitly for both linear and nonlinear probes, and (b) compare temporal summary features of fixed dimension (`D_delta` difference features `d`, and compact `k`-lag temporal aggregates `D_agg` whose dimension is **equal** to single-frame `d`) so H3 has a strictly parameter-count-matched comparison alongside full concatenation.
  - **H3 Supported** if `D_concat_4` or `D_delta_4` improves horizontal/vertical direction accuracy over single-frame `S_1` on validation-selected best configuration with paired episode-level 95% CI lower bound **> 0** and point-estimate improvement **≥ 5 percentage points** (minimum meaningful direction gain pre-declared), without velocity MAE worsening by >10%. Note: single-frame direction accuracy is expected to be modest (2-frame max-pool ghosting may leak some motion hint into `S_1` — we measure it, never assume chance level = 50%!). Direction accuracy is compared against both 50% coin-flip and the validation-estimated single-frame baseline.
  - **H3 Partial / Null / Falsified** reported according to CI outcomes; if single-frame `S_1` already achieves very high direction accuracy (>90%) due to frame-skip max-pool ghosting, that finding is explicitly highlighted as an artifact of our observation wrapper (valuable negative/contextual insight).

### H4 — Predictive usefulness: action-conditioned outcomes (P1.5, Stage 3)
**Question:** Does the representation preserve enough information to predict relevant environmental outcomes when combined with an action?

- **Strict input separation:**
  - Encoder sees only observations (`z_t` from `o_t` plus allowed observation history for temporal methods). Action is **never** an input to encoder.
  - Predictor receives `[encode_state_representation, encode(a_t)]` (separately concatenated one-hot `a_t` of dim 4; plus explicit per-action interaction features `[z·1(a=a_j)]` in a reported linear variant) and outputs targets in **common physical ground-truth space**:
    - `next_ball_x, next_ball_y` (on transitions where `next_ball_present` is True — ball visible in `o_{t+1}`),
    - `next_our_paddle_y, next_cpu_paddle_y` (all non-terminal-past transitions),
    - `next_vx, next_vy` (next-interval displacement into the following frame where defined — primary velocity target: actual displacement of `o_{t+1} → o_{t+2}` i.e. immediate next velocity after action, on valid transitions),
    - `r_t` (scalar reward — zero on most steps, so report **score-event classification** `score_event = (r_t != 0)` accuracy, macro-F1, and AUROC computed by closed-form rank statistic — plus Brier score rather than misleading accuracy alone on 99%-zero labels!),
    - `terminated_t` (episode-end flag; evaluated via macro-F1/Brier and base rate).
- **Predictors (identical families, `λ` grid, and train/val procedure for every encoder):**
  - Persistence / no-change baseline predictor: `next_pos_hat = current_pos_hat_from_probe` (or true current position in a separate oracle-persistence reference — report both clearly: **persistence on predicted state** and **oracle persistence** `true_pos_t` upper reference).
  - Linear ridge on `[z_t, one_hot(a_t)]`.
  - Random-feature nonlinear ridge on `[z_t, one_hot(a_t)]` with `H_probe = 512` fixed hidden units across encoders.
  - **Oracle-state predictor** (diagnostic upper reference, never mixed with representation inputs): same linear & nonlinear ridge families fed ground-truth current physical state `[ball_x, ball_y, our_paddle_y, cpu_paddle_y, vx, vy]` standardized + `one_hot(a_t)`. Gives an achievable reference error for next-state prediction given true physical state.
- **Primary metrics:** next ball `x` and `y` normalized MAE & RMSE (reported in 64×64 pixels and as fraction of court extent — court height ~50 px in 64×64, width ~58 px), next paddle y MAE, score-event macro-F1 / Brier skill score over base-rate predictor, plus `R²` on continuous targets. Within-latent prediction error (`||z_{t+1} − ẑ_{t+1}||`) is **explicitly excluded from primary cross-method tables** (allowed only as an isolated supplementary column inside each encoder's own block labeled "not comparable across encoders").
- **Pre-declared acceptance criteria:**
  - **H4 Supported for representation `R`** if its action-conditioned predictor beats the **no-change/persistence baseline** on next ball position MAE with paired episode-level 95% CI excluding 0 **and** achieves next-state position MAE within `τ_pos = 2.0` px of the best compared encoder's MAE (or the oracle-state predictor's non-inferiority margin — we report both comparisons transparently).
  - **H4 verdicts** reported per method (`Supported`, `Mixed` across targets, `Falsified`, `Inconclusive` if CIs cross tolerance).

### H5 — Robustness to irrelevant visual variation (P1.4, Stage 3)
**Question:** Is the representation less sensitive to irrelevant visual changes while remaining sensitive to meaningful environmental changes?

- **Nuisance transforms (applied to saved `uint8 (64,64,3)` observations; ground-truth labels by construction unchanged because no simulator step occurs):**
  - `N1_brightness_dark`: multiply pixel values by `0.80` (`uint8` round, clip 0–255).
  - `N2_brightness_bright`: multiply pixel values by `1.20` (`uint8` round, clip 0–255).
  - `N3_gamma_soft`: `255 * (x/255)^0.8`.
  - `N4_gamma_hard`: `255 * (x/255)^1.25`.
  - Each transform is **verified before evaluation** on test frames: assert (a) ground-truth labels are identical (trivially true since no physics runs, also assert file integrity), and (b) **essential visual evidence is not removed**: on frames with `ball_present == True`, ball-region local contrast `(max_lum_in_ball_5x5 − median_court_bg_lum)` remains **≥ 0.10 in `[0,1]` luminance** (measured threshold vs typical ball contrast ~`0.28` above background — asserted ≥90% of ball-present frames pass, else that transform is flagged as evidence-removing and reported separately rather than used as a clean nuisance test). Pre-declare pass criterion: ≥95% of ball-present frames must preserve ball local contrast ≥ 0.10 for transform to be counted as a valid nuisance perturbation.
- **Meaningful state changes (for paired sensitivity comparison):**
  - Shift ball position by a meaningful physical delta — since we cannot re-render ALE at an arbitrary state without moving simulator state, how do we construct **paired meaningful variations** cleanly?
  - Valid, exact, leakage-free approach: use **matched pairs of real frames from the same trajectory or similar serve-phase**? Cleaner: use simulator state cloning (`ale.cloneState() / restoreState()` + RAM sprite position offset or action-induced step) — but modifying RAM position bytes can diverge display from internal state. **Cleanest physically exact approach:** collect paired frames inside ALE by cloning emulator state `S` at `t`, taking two different action sequences over a small fixed `Δ = 2` raw ALE steps (e.g. branch A steps action `NOOP` twice vs branch B steps our paddle `UP` twice from an identical cloned state — producing real simulator frames whose underlying paddle position differs by a measured ground-truth amount `Δpaddle_y` of ~4–8 native px while scenery/ball remain nearly identical). That gives **genuinely meaningful ground-truth state changes with exact ground-truth labels and real rendered pixels**, rather than fake image cut-and-paste. We pre-declare this cloned-state branching procedure for meaningful paired perturbations (branch actions `{NOOP, UP, DOWN}` for 2 raw frames from 500 cloned training/validation-independent held-out test states — 500 test states sampled across test episodes with fixed seed) and report actual measured `|Δpaddle_y|` magnitude alongside feature distances.
- **Probe training:** Primary robustness probes are trained and `λ`-selected **only on clean (untransformed) training observations** and frozen — then evaluated on clean test vs transformed test observations. (Any probe retrained on augmented data would test augmentation training, not representation invariance; not done in primary.)
- **Pre-declared metrics (normalized, scale-free):**
  1. State estimation MAE on clean test, MAE under each nuisance transform, and **relative MAE degradation** `(MAE_nuisance − MAE_clean) / MAE_clean` (with episode-clustered bootstrap 95% CI).
  2. **Standardized paired feature distance** under nuisance changes: `d_nuis = ||(z(x') − z(x)) / σ_train||₂ / √d` (RMS per-dimension standardized change, dimension- and scale-normalized so different `d` and units are comparable).
  3. **Meaningful-change standardized distance** `d_mean = ||(z(x_meaningful_branch) − z(x_base_branch)) / σ_train||₂ / √d` on cloned-state branch pairs (normalized identically with clean train `σ_train`), plus **state-estimation error on branch states** to confirm probes can actually read the meaningful difference (distance alone is not enough per brief).
  4. **Selectivity ratio** `R_sel = median(d_nuis) / median(d_mean)` with paired 95% CI (lower = cleaner separation of nuisance from meaningful state change; if branch state change is tiny `d_mean` is near 0, report both branch `|Δpaddle_y|` and distances and avoid dividing by near-zero median — use ratio of medians with CI on log ratio).
- **Pre-declared acceptance criteria:**
  - **H5 Supported** for method `R` if, averaged over the valid nuisance transforms `N1..N4`, relative position-MAE degradation is **≤ 20%** (with 95% CI upper bound ≤ 20% for clean pass, straddling reported as trade-off) **and** `R` is not worse than `A_16` (raw pixels) on either relative MAE degradation or selectivity ratio `R_sel` (paired CIs reported).

### H6 — Practical downstream utility: MFEC on Pong as functional perception validator (P1.6, Stage 4 — GATED, not part of Stages 1–3)

**Question:** Does a representation that supplies compact state features actually support online non-backpropagating value learning and decision-making better than raw pixels or existing GAR keys?

#### Is validating perception with MFEC on Pong a good idea? (pre-declared rationale & caveats)
Using MFEC on Pong is a **strong practical downstream validator — provided it is paired with our diagnostic probes and its distance-scale confound is controlled**, not used as the sole measure of perception:
- **Why it is strong:**
  1. MFEC is a pure non-backprop learner (no gradients anywhere) directly aligned with GAR's goal. It learns **by nearest-neighbor lookup of keys**: states whose keys sit close together share value estimates. That directly tests whether a representation's *similarity geometry* groups states with similar consequences.
  2. MFEC has **proven dynamic range on Pong in this repo**: on GAR's frozen lens keys it reached mean greedy returns around `-18.07` (scoring multiple points per game), whereas GAR-1's full loop stayed at `-21.00` (0 points). A validator pinned at the `-21` floor (like GAR-1 full loop or Pure Rule Book currently) cannot discriminate between better and worse representations; MFEC can.
  3. It is fast, simple to run identically across representations, and has zero learned encoder weights (`baselines/mfec.py` unmodified).
- **Why MFEC alone is NOT sufficient (and how protocol controls it):**
  1. *Distance/bandwidth confounding:* MFEC uses cosine distance `d = 1 − k · k_note` and Gaussian kernel `w = exp(−d²/(2·sigma_k²))` plus merge threshold `merge_dist`. Raw pixel vectors have shared dark/brown background dominance so their cosine distances are tiny compared with eigenfilter `k_t` distances. Fixed `sigma_k=0.15` would make one representation hyper-sensitive and another nearly uniform → comparing representations at fixed stock `sigma_k` would partly test kernel mismatch. **Control:** L2-normalize all keys to unit length and tune `(sigma_k, merge_dist)` for every arm over an **identical, pre-declared scale-free 4-point grid** on validation seeds only (below).
  2. *MFEC's neutral-0.0 prior & exploration:* uncovered actions receive `Q=0.0`, which acts as optimism on Pong (actions with negative average returns look worse than untried ones), plus `eps_random=0.05`. This helps MFEC explore independently of small feature differences, which can mask subtle perceptual improvements or losses. **Control:** identical `eps_random=0.05` and `0.0` fallback for all arms; never change exploration settings per arm.
  3. *Reward sparsity masks information loss:* Pong return only cares about paddle positioning near the ball's crossing height — MFEC can get good return from a representation that loses ball **velocity** or fine position precision. Conversely a probe-strong representation can get mediocre MFEC return if key neighborhoods mix different values (aliasing). **Control:** report H1–H5 probe results alongside H6 results as two separate, non-substitutable evidence columns, and explicitly state when they diverge (never claim "MFEC improved ⇒ all perceptual info improved").
  4. *Discrete integer scores and seed variance:* greedy Pong returns take discrete point values (`-21, -20, ...`) and vary with policy trajectory. **Control:** `n_seeds = 5` test seeds, paired per-seed reporting, fixed greedy eval episodes `[7000..7004]` on separate persistent eval workers, `eps=0` and zero writes on `snapshot_for_eval()`, and no headline single best episode.

#### Gate to enter Stage 4
Stages 1–3 completed with reliable pipeline (all leakage/label tests passing) and **Stage 4 arm list + frozen per-arm MFEC configs committed and hashed BEFORE any test seed `[0..4]` runs**. Researcher approval is required to enter Stage 4.

#### Lived warm-up encoder rule for MFEC (one-stream online learning, no offline train episodes)
- Online MFEC runs never touch the P1.1 offline `Train` episode files. Instead, for each seed `S` and env schedule, the runner first generates ONE 2,000-transition random-action warm-up stream on the real Pong environment (`PCG64(S + 300_000)`) and replays it into every arm's first 2,000 decision steps (`run_shared_warmup`). Every filter bank (`SensoryLens` `F`, `mu_f`, `sigma_f`, and spatial filter derivations) fits **only on those first 2,000 lived transitions**, then freezes permanently. `A_16`/`A_32` need no filter fitting. Temporal/state context (`C`, `D`) is computed online frame by frame from the causal observation stream only.
- This gives every arm **bit-identical warm-up experience and bit-identical base filter bank** per seed (`lens_sha256` asserted equal across arms), while keeping all learning strictly online from the agent's single ongoing Pong stream with zero dataset splits in agent experience.
- For MFEC lookup, each method produces a state vector `r_t` (`A_16` 256-d, `B_k` 512-d `k_t` already unit-norm (L2-normalizing again is identity), `C` variant state dim, `D` temporal state dim), converted to unit-norm key `k_t = r_t / (||r_t||₂ + 1e-12)`.

#### Arms (all use identical `ExternalKeyMFEC` code; only `encoder` differs)
- `MFEC_Raw_A16`: Method A `A_16` (256-d raw downsampled gray).
- `MFEC_Lens_Bk` (reference arm): Method B `B_k` (`k_t`, existing GAR-1 lens lookup key) — reference baseline against which other representations are compared.
- `MFEC_Spatial_C` (only if Stage 2 produced a validated winner on validation): best `C` variant by validation position MAE (pre-declared winner rule; if no C variant beats `B_f` on validation position MAE, **skip** `MFEC_Spatial_C` and report it skipped — do not force a losing offline representation into downstream runs or substitute a non-winning C).
- `MFEC_Temporal_D` (only if Stage 3 produced a validated winner on validation): best `D` variant by validation velocity/direction metrics under the same pre-declared rule (skipped with explanation if temporal variants show no validated gain on validation — reported as negative/null offline-to-downstream finding).
- Sanity check row (not an arm we tune): stock `baselines.mfec.MFEC` run with stock defaults on the same test seeds `[0..4]` as an external consistency check — because `MFEC_Lens_Bk` and stock MFEC both fit on the exact same 2,000-step shared warm-up `W_seed` and receive identical online experience under a seeded action policy, their learned tables are expected to match closely (any difference isolated to key normalization/adapter wiring, verified by unit tests).

#### Shared MFEC hyperparameters (identical across all arms)
`max_notes = 20,000`, `k_neighbors = 10`, `gamma = 0.95` (Monte Carlo discount in `_flush_mc_segment`), `eps_random = 0.05`, `action_dim = 4`, frame skip `4`, Pong reward = native ALE summed reward. Capacity `20,000` and `gamma` are **never** tuned per arm.

#### Equal-budget validation selection of `(sigma_k, merge_dist)` per arm (validation seeds ONLY)
Because representations have different cosine-distance distributions on unit-normalized keys, we use a **scale-free 4-point grid computed from each arm's own shared warm-up key statistics** so every arm gets **exactly 4 candidates, identical tuning budget, and zero test-seed exposure**:
1. Each arm replays a shared warm-up stream `W_seed` for validation seeds `{101, 102}`: uniform random actions on Pong from `np.random.Generator(np.random.PCG64(seed + 300_000))` for **2,000 decisions** (8,000 raw frames; resets env with fresh reset when `terminated or truncated`, recording exact flags), saved under `results/perception/mfec_warmup/warmup_seed{S}.npz` and SHA-256 recorded. All arms for a given seed see the **exact same warm-up transitions**.
2. Using the 2,000 warm-up keys of arm `m` (keys grouped per action label recorded during warm-up):
   - `d_1nn(m)` = median over warm-up steps of the nearest other warm-up key's cosine distance **for the same action** (excluding self; floor `1e-4`).
   - `d_10nn(m)` = median of the 10th-nearest same-action warm-up key's cosine distance (floor `d_1nn`).
3. Pre-declared 4 candidate pairs `(merge_dist, sigma_k)` (identical multipliers for every method):
   - Candidate 1: `(merge_dist = d_1nn, sigma_k = 0.25 * d_10nn)`
   - Candidate 2: `(merge_dist = d_1nn, sigma_k = 0.50 * d_10nn)`
   - Candidate 3: `(merge_dist = 2 * d_1nn, sigma_k = 0.50 * d_10nn)`
   - Candidate 4: `(merge_dist = 2 * d_1nn, sigma_k = 1.00 * d_10nn)`
   (Also log where stock `0.002` and `0.15` land relative to `d_1nn` and `d_10nn` for transparency.)
4. Selection score on **validation env seeds `{101, 102}` only**: train each candidate on live Pong starting from env reset `seed = 500_000 + val_seed`, after replaying the shared 2,000-decision warm-up keys into `ExternalKeyMFEC.run_shared_warmup_keys(...)`, for **50,000 post-warm-up live raw frames**, then run `snapshot_for_eval()` for **3 greedy episodes on fixed validation eval seeds `[8000, 8001, 8002]`** (`eps=0`, zero learning/writes; greedy returns averaged over 3 episodes × 2 val seeds = 6 episodes per candidate, 2 training seeds). Select candidate with highest mean validation greedy return; ties broken by smaller `sigma_k`, then smaller `merge_dist` (pre-declared deterministic order).
5. Write frozen `configs/perception/mfec_frozen_<arm>.yaml` per arm with `SHA-256`, commit to git, and **never edit afterwards**.

#### Test-seed evaluation (frozen configs, fixed seeds)
- **Test seeds:** `[0, 1, 2, 3, 4]` (`n_seeds = 5` — 5 independent training runs per arm, never cherry-picked).
- **Budgets:** `[25,000, 50,000, 100,000, 250,000]` **post-warm-up live raw frames** (plus decision steps recorded; shared 8,000-frame warm-up is outside budgets and identical per seed across arms — verify warm-up file SHA-256 equality across arms of same seed in runner!).
- **Greedy evaluation:** at each budget `snapshot_for_eval()` run on **separate persistent `eval_env` instances** with fixed eval seeds `[7000, 7001, 7002, 7003, 7004]` — 5 full greedy episodes per seed per budget (`eps = 0`, zero learning, zero memory writes/merges/evictions). Eval workers never receive training stream permutations (stationary Pong physics only; no A→B swap in primary H6 — clean stationary test of learned value quality).
- **Primary metrics:**
  1. Greedy episode return: mean ± std and min–max across `n_seeds = 5` seeds (each seed summarized by its 5-episode mean), and per-budget and curve average (mean over the 4 budgets — pre-declared summary metric so a single noisy budget checkpoint does not decide verdict).
  2. Learning speed: (a) budget first reaching pre-declared mean greedy return `≥ -18.0` (threshold anchored to stock MFEC's demonstrated `-18.07` level; if no seed reaches it, report `not reached` and censoring budget 250k — never interpolate past end), and (b) area under mean greedy-return-vs-raw-frames curve normalized by budget span (reported alongside mean across budgets — they are affine-related and labeled clearly).
  3. Cost: perception latency per decision (online `process` ms mean/p95), total training decisions/s, peak GPU/RSS memory, and MFEC table size utilization (`size / 20,000`) and merge fraction (reported as diagnostic of key neighborhood structure — not tuned on test).
- **Pre-declared H6 acceptance criteria:**
  - Primary comparison for each candidate arm (`MFEC_Raw_A16`, `MFEC_Spatial_C`, `MFEC_Temporal_D`) is against **`MFEC_Lens_Bk`** (existing GAR lens key with equal validation tuning). Also report all arms against `MFEC_Raw_A16` (raw pixel reference) and stock `MFEC` sanity row.
  - **H6 Supported for a candidate representation** if its mean greedy return averaged across `[50k, 100k, 250k]` budgets exceeds `MFEC_Lens_Bk`'s by a positive paired seed difference with **bootstrap 95% CI over the 5 seeds excluding 0** AND it beats (or ties within seed-paired CI) `MFEC_Raw_A16`. With `n = 5` seeds CI estimation is limited — we also report exact sign consistency across the 5 seeds (`k/5` seeds improved), raw per-seed table, and explicitly label any win resting on 3/5 or fewer seeds as **Mixed / inconclusive**.
  - **H6 Mixed / Null / Negative** reported directly if gains are inconsistent, overlap raw pixels, or fail to transfer offline probe improvements into MFEC returns. Offline-only gains are still reported as valid perception findings.
  - **Never** describe any MFEC downstream result as reversing GAR-1's H1 falsification or as a GAR-1 full-architecture benchmark win.

#### H6 Early-Run Addendum (written 2026-12-28 before any MFEC validation or test run starts, on researcher's explicit request)

1. **Researcher direction:** the researcher asked why MFEC-on-Pong wasn't used yet to validate perception and instructed us to run MFEC validation now (`PROCEED!!` on Option A). We therefore execute H6 **early (immediately after P1.2, before P1.3–P1.5)**, with the full H6 protocol controls above kept intact. P1.3–P1.5 remain pending. GAR-1's Phase C negative results and kill rules remain unchanged; H6 validates MFEC as a downstream consumer of perception, not GAR-1.
2. **C_8x8 eligibility under the H6 C-variant rule:** the H6 text above allows `MFEC_Spatial_C` when a C variant beats `B_f` on **validation position MAE**. In P1.2's frozen Validation metrics (`P1_2_FROZEN_CONFIG.json`), `C_8x8` beat `B_f` clearly on position MAE: linear mean-3 `2.02` vs `5.24` px and RFF-512 mean-3 `4.92` vs `5.42` px. Its name in this run is `MFEC_Spatial_C8x8`. **Simultaneously disclosed:** H2's pre-registered dimension-matched 256-d hypothesis was `Null` on Test, so `C_8x8` (1024-d) must **not** be described as a validated 256-d architecture winner — only as a higher-dimensional representation that outperformed `B_f` on validation position MAE and showed sharp k-NN ball geometry.
3. **Exact single `(merge_dist, sigma_k)` scale anchor per arm:** `d_1nn(m)` and `d_10nn(m)` medians are computed per validation warm-up seed `{101, 102}` and **averaged across those two validation seeds** (`d_1nn = mean(d_1nn_s101, d_1nn_s102)`, same for `d_10nn`) so one candidate grid and one frozen YAML pair applies identically across both validation seeds and all test seeds.
4. **Budget & checkpoint semantics:** budgets `[25k, 50k, 100k, 250k]` count **post-warm-up live raw frames** (`scorer['raw_frames_advanced']`) on the live training worker starting from `reset(seed = seed + 500_000)` after the shared 2,000-transition warm-up is replayed into memory via `run_shared_warmup`. When a budget threshold is crossed mid-episode, the frozen snapshot is evaluated on separate workers and the **live training episode continues unbroken**. Warm-up file initial env reset is `seed + 300_000`, random action draws from `PCG64(seed + 300_000)`, resets without seed on `terminated or truncated`. Shared warm-up SHA-256 and lens SHA-256 are asserted identical across arms for each seed.
5. **Evaluation purity & tie-breaking:** one fresh `snapshot_for_eval()` is taken **per greedy eval episode** (for stock `MFEC` sanity row this prevents its internal episode buffer from carrying writes across episodes; `ExternalKeyMFEC` also has a strict `_eval` zero-write guard). Per-episode `tie_rng` is seeded to `12345 + ep_idx` and `eps_rng` to `12345 + ep_idx` on every snapshot. Runner asserts bit-exact table/Q/key/signature equality on the training agent before and after every greedy eval block. Eval episodes run to natural termination with a safety cap of 7,500 decisions (`reached_terminal` recorded per episode).
6. **Checkpoint files:** `last.ckpt.pt` (overwritten at each budget) and `ckpt_final.pt` (at 250k) are saved per run, plus `summary.json`, `episodes.csv`, `eval_checkpoints.csv`, `run_meta.json`, and real `observed_frames_<budget>.png` contact sheets. Runner `--phase test` resumes by skipping completed `run_key`s.
7. **Compute device, exact-math vectorization, and wall cap (engineering pre-declaration):**
   - Per-step profiling showed CUDA was launch/sync-bound on tiny 64×64 patches (`~139` dec/s for `B_k`, `43` dec/s for stock MFEC), whereas CPU float32 torch (`torch.set_num_threads(4)`) ran 2–3× faster (`B_k` `209` dec/s, `A_16` `382` dec/s, `C_8x8` `202` dec/s, warm-up `2.4 s` vs `12.2 s`). **All arms in validation and test run on CPU float32 with 4 threads** (identical precision, device, and thread count across arms; `device` and `torch_version` recorded in `run_meta.json`).
   - Lookup evaluation uses `vectorized_q_values` (non-action distances masked to `+inf` before one `topk`, padded `inf` slots given weight `0` so weighted means and denominators are algebraically identical to stock per-action loops; unit-tested `allclose(atol=1e-5)` vs stock `_q_values`). Untuned sanity row `MFEC_Stock` uses `StockMFECFastQ` (stock `MFEC` subclass overriding **only** `_q_values` with this identical math, keeping stock `merge_dist=0.002, sigma_k=0.15` untuned). ExternalKeyMFEC `B_k` golden-equivalence tests against unmodified `baselines.mfec.MFEC` pass (warm-up keys/Q bit-identical; live action agreement ≥98%).
   - `--phase test` checks a wall-time cap (default **170 minutes**) **only between runs** (never interrupts a running episode or checkpoint mid-way). If the cap stops before all 5 seeds complete, all completed seeds are reported with exact per-cell `n_seeds` and H6's pre-registered small-seed labeling rule applies (any win resting on `<5` seeds flagged Mixed/inconclusive where appropriate).

---

## 2. Experimental environment & dataset collection plan

- **Environment:** `ALE/Pong-v5` via `environments.pong_worker.make_env({"frame_skip": 4})` — already supported, exact GAR pixel pipeline (64×64 uint8, PIL bilinear resize, 2-frame luminance max-pool, reduced 4 actions, native ALE summed reward). No new environment introduced.
- **Software versions (recorded in every manifest):** Python (`3.12` in `.venv-gym` — exact interpreter version string recorded), `ale_py 0.12.1`, `gymnasium 1.4.0`, `numpy 2.5.5`, `PIL 13.0.0`; encoding/probe side `.venv` Python with `torch 2.11.0+cu128`, CUDA device `NVIDIA GeForce RTX 5050 Laptop GPU` (compute capability printed & recorded).
- **Observation sampling interval:** 1 decision step = `4` raw ALE frames (`frame_skip=4`, ALE internal `frameskip=1`, `repeat_action_probability=0.0`). No frame subsampling within episodes beyond this fixed decision cadence.

### Collection policies (documented, diverse — never only one narrow policy)
Episodes are assigned cyclically to three policy families using a deterministic episode-index schedule so **all three policies appear in train, validation, and test splits**:
1. **`random_uniform` (⅓ of episodes):** uniform action from `0..3` drawn from a dedicated NumPy `PCG64(seed + episode_idx)` generator. Explores varied trajectories; many serve pauses and unforced losses.
2. **`ball_tracker_noisy` (⅓ of episodes):** a **scorer-side collection-only scripted policy** (in `collect_dataset.py`, never inside `gar/` or `perception/` encoders) that reads current native ball `y` and our paddle `y` from pixel sprite rows (computed from `obs` or scorer-side RAM — recorded explicitly as scorer-only collection policy using RAM `[51]` and `[54]` solely to steer the collector, never fed to encoders), chooses action `2` (UP) if `ball_y < paddle_y - deadband`, `3` (DOWN) if `ball_y > paddle_y + deadband`, else `0` (NOOP), with `eps_noise` exploration replacing choice by uniform random action with probability `eps_noise ∈ {0.05, 0.15}` randomized per episode. Produces long rallies, paddle hits, varied ball vertical speeds, and ball speeds after paddle collisions.
3. **`sweep_hold_mix` (⅓ of episodes):** randomized structured action bouts — holds a fixed random action for `L ~ UniformInt[8, 40]` decision steps before switching to a new random action (including FIRE/NOOP bouts) and occasionally mixes in `ball_tracker_noisy` bouts. Covers sustained UP/DOWN paddle sweeps to extreme top/bottom positions that pure reactive trackers might under-visit.

**Why not uniform random only:** in Phase C uniform random produced 0–21 losses every game (~83% serve pauses, few paddle contacts). Mixing policies ensures coverage of ball positions across the full court width, all directions, post-hit speeds, paddle extremes, collisions, and scoring/terminal events. Exact policy assignment per `episode_id` and its parameters are recorded in `manifest.json` and `episodes.csv`.

### Split by complete episodes with disjoint seed blocks (zero temporal/frame leakage)
All episodes run to natural termination (`terminated == True`, Pong score limit) up to a hard cap of **2,500 decision steps per episode** (10,000 raw frames — well above typical 764-decision game length; if cap is reached `truncated=True` is recorded for that final transition and episode length logged). Episode count is fixed in advance:

| Split | Episodes (`n_ep`) | Episode indices | Environment reset seeds (`seed_base + ep_idx`) | Approx. decision frames (expected range) |
|---|---:|---|---|---|
| **Train** | **60** | `0..59` | `env_seed = 50_000 + ep_idx` | ~45k–90k transitions (expected ~55k; exact logged) |
| **Validation** | **16** | `60..75` | `env_seed = 60_000 + (ep_idx − 60)` | ~12k–25k |
| **Test (held-out)** | **36** | `76..111` | `env_seed = 70_000 + (ep_idx − 76)` | ~27k–54k |

**Total episodes = 60 + 16 + 36 = 112.** (All P1.1–P1.5 scripts read `splits.json` counts and assert their sum equals total collected episodes and pairwise intersection is empty; no hardcoded count overrides.)

- **Independence units:** Train uses 60 independent environment episodes (`env_seed = 50_000..50_059`), Validation uses 16 (`60_000..60_015`), and Test uses **36** (`70_000..70_035`, with 12 episodes per policy family) — pairwise disjoint environment seed blocks and disjoint `episode_id` sets. Splitting is **strictly by whole episode**: no episode contributes frames to more than one split. Primary uncertainty uses **episode-cluster bootstrap over the 36 independent test episodes** (10,000 resamples, resampling whole episode IDs with replacement and carrying all their frames together; paired across methods on identical resampled episodes). Individual frames from the same episode are never treated as independent statistical samples.

### Ground-truth label calibration and leakage firewall
- Encoder sees **only** `data.npz` pixel arrays (`obs`, or `next_obs` for transition targets). Encoder API has no parameter for `labels`, `reward`, `action`, `info`, or RAM.
- Label coordinates (`ball_x, ball_y` in 64×64 px, `our_paddle_y, cpu_paddle_y` in 64×64 px) are computed by converting RAM registers (`49, 54, 51, 50`) via linear mapping coefficients **fitted on training observations only** against native sprite pixel centroids on a calibration sample of 2,000 training frames where sprite detection is unambiguous, then mapped to 64×64 pixel-center coordinates `u = (x_native + 0.5)·(64/160) − 0.5`, `v = (y_native + 0.5)·(64/210) − 0.5`.
  - Validation assertion before dataset freeze: mapping residual on held-out **training-only** calibration frames has MAE `< 0.5` native pixels (expected ~0.05 px from Stage 0 check); on a 200-frame sample from **validation** split (still pre-freeze of test), verify RAM `ball_x` / `ball_y` labels match independent pixel detections with median error `< 1.0` native pixel. Labels are never hand-edited.
- `agent_score` and `cpu_score` labels computed as cumulative sums of `+1` and `-1` scalar rewards (exact ALE point rewards); RAM score byte `RAM[14]` cross-checked only if verified, never trusted unchecked.
- `in_play` / `ball_present` = `RAM[11] == 0` and valid ball coordinate (verified against absence/presence of small white ball sprite in native frames on a validation sample with ≥98% agreement assertion; report exact measured agreement rate).

### Train / validation / test discipline & test freeze
1. **Filter fitting (`B`, `C` base `F`):** fit on the first `2,000` training transitions in ascending `episode_id` order (all belong to **Train** episodes `0..59`). Never touch validation or test.
2. **All normalizations** (`mu`, `sigma` for probes, features, and targets, and label-calibration constants) fitted on **Train** only.
3. **Validation** used solely for: `λ` selection of ridge probes/predictors (`λ ∈ {0.01, 0.1, 1.0, 10.0} × N_train`), selecting base representation for Method D (pre-declared rule in H3 above), and any Stage 4 hyperparameter checks on separate validation env seeds.
4. **Test freeze:** Once P1.1 (and per-stage) code, hyperparameters, and config are frozen and committed, the held-out **36 test episodes** are evaluated **once per pre-declared method and probe configuration** with fixed probe seeds. Test labels are not inspected for metric-driven redesign. If a bug invalidates a run, mark it `INVALID` with reason in `docs/research/P1_RESULTS.md` (never delete failed logs; write `INVALID_REASON.txt`), fix in a new git commit, and report both invalidation and clean re-run transparently.
5. **Random seeds:** NumPy `PCG64` streams separated by purpose (collection actions `seed_base + ep_idx`, random-feature matrices fixed `seed = 20260 + H_probe` — identical `W_rf` distribution across encoders, explicit seed logged; bootstrap `seed = 99991`).

---

## 3. Metrics, uncertainty, and statistical procedures

- **Regression metrics:** MAE, RMSE (in 64×64 pixels), Normalized RMSE (`RMSE / std_train_target`, dimensionless fraction of target standard deviation), `R² = 1 − MSE_test / Var_train_target` (computed against train-mean baseline so negative R² honestly shows worse-than-predicting-train-mean; also report test-baseline R²). Report per-target values and macro-average across the target group.
- **Classification metrics:** accuracy, macro-F1 (computed per class from confusion counts, unweighted mean over classes present in ground truth, zero-division handled as 0 with reporting), majority-class baseline accuracy (so 99%-zero score events aren't faked as "99% accurate"), and Brier score where probabilistic scores are available (linear ridge score mapped via clip to `[0,1]` for Brier diagnostic alongside threshold `0.5` / `0` classification — stated explicitly as ridge-score classifier, not a calibrated logistic model).
- **Dimensionality, memory & compute metrics:**
  - Feature dimension `d` and bytes per state vector (`d × 4` bytes for float32).
  - **Extraction latency:** measured in agent `.venv` on the target device (primary `cuda`, plus CPU reported for reference) with `perf_counter`:
    - Warm up 200 frames; then encode 5,000 individual frames sequentially in online `process(observation, history)` mode (measuring full single-frame latency including host-to-device transfer if device is CUDA — report both device-resident and end-to-end uint8-array-in latency, median and p95 per-frame ms, plus throughput frames/s).
    - Batched offline `encode_episode` throughput (frames/s on batches of 256 frames) reported separately.
  - **Memory cost:** fitted encoder parameter bytes (`F`, `mu_f`, `sigma_f` byte counts) and peak process RSS delta during encoding measured via `psutil` (already installed? check — if `psutil` not in `.venv`, use `/proc/self/status` `VmRSS` pure Python on Linux with cross-platform fallback `resource.getrusage` — zero new installs). Probe training time and peak matrix size `(d+1)×(d+1)` reported.
- **Uncertainty at the right unit of analysis:**
  - Adjacent frames within an episode are strongly autocorrelated → **never** compute standard errors over frames as if independent.
  - Primary uncertainty: **episode-cluster bootstrap** over the **36 held-out test episodes** (`B = 2,000` resamples with replacement of complete episode IDs; all frames of a resampled episode stay together). Report **per-method mean** and **95% percentile confidence intervals** `[p2.5, p97.5]`, plus individual per-episode metric distributions (`min, median, max`).
  - Paired comparisons: within each bootstrap resample compute `metric(method_R) − metric(method_ref)` on the **same resampled episodes** (paired on identical frames). Report mean paired delta, 95% CI, and fraction of test episodes where method R beats reference (`win_rate` out of 36 episodes).
  - Multi-seed variation: encoder lens fitting is deterministic given training data (`SensoryLens` fit on fixed training stream is deterministic; verify determinism test `lens_sha256` identical across two fits). Probe random-feature matrices use fixed seeds; to check random-feature sensitivity we run **3 fixed probe random seeds `{11, 22, 33}`** and report results averaged over them plus variation across those 3 seeds (mean of per-seed episode-bootstrap CIs and std across the 3 probe seeds reported separately). Linear ridge has 0 random-seed variance (deterministic).

---

## 4. Stage execution order, gates, and mandatory stop conditions

| Stage | Scope | Gate to proceed to next stage |
|---|---|---|
| **Stage 0** (this deliverable) | Audit + architecture + protocol; cleanup of repo/results; no GAR-1 modifications. | Researcher reviews and approves Stage 0 before implementation. |
| **Stage 1 — P1.1** | Implement `perception/` data collection, label builder, episode splits, encoders `A_16, A_32, B_f, B_z, B_k`, closed-form probes, tests, and run P1.1 once on frozen test set. Deliver results section + `P1_RESULTS.md` update. | Pipeline validated: all separation/no-leakage/label-accuracy tests pass; dataset distributions logged; results reproducible by re-running script. Researcher reviews P1.1 findings before Stage 2 (milestone-by-milestone discipline per researcher instruction). |
| **Stage 2 — P1.2** | Implement `C_2x2, C_4x4_disjoint, C_8x8`, unit tests for pooling shapes/overlap determinism, run P1.2 with identical dataset & splits. | Researcher review of H2. |
| **Stage 3 — P1.3, P1.4, P1.5** | Temporal `D` (H3), robustness transforms + cloned-state meaningful branches (H5), action-conditioned common-target prediction (H4). Run in pre-declared order P1.3 → P1.4 → P1.5 on same frozen dataset. | All offline evidence and pipeline validated. |
| **Stage 4 — P1.6** | Downstream fixed-learner evaluation (H6) comparing representations only — isolated from GAR-1, non-backprop MFEC learner, frozen Stage 4 config committed before test seeds. | Researcher approval required to enter Stage 4. |

### Mandatory stop conditions (stop and report to researcher — do not silently work around)
- Ground-truth RAM labels fail pixel cross-check or `ball_present` agreement assertions (<98%) → stop rather than training on unreliable labels.
- Any leakage detected (episode shared across splits, future frame in H3 velocity label, current action/reward in encoder input, label file opened by encoder module) → invalidate affected results in writing, fix, re-run cleanly.
- Requirement to change GAR-1 baseline equations/defaults or to override GAR-1 H1/H2 stopping decisions → stop and ask researcher.
- Non-reproducible results across re-run with identical seeds/config → stop and report before interpreting.
- Runtime/compute budget: offline dataset collection capped at ~20 minutes wall clock (96 episodes expected to collect in ~3–6 minutes at ~300–600 decision steps/s per worker process without rendering overhead; single-process collection in `.venv-gym`); offline P1.1 probe experiments capped at ~20 minutes on RTX 5050. If exceeded, report progress and partial state honestly without silently shrinking test set.

---

## 5. Tests required before Stage 1 results are accepted (mapped to brief §13)

1. Input validation: wrong shape/dtype (non-3D RGB, non-64×64 when wrapper output expected, NaN/float input where uint8 required) raises clean `ValueError`; uint8 vs float behavior explicitly tested.
2. Preprocessing: `rgb_to_gray` correctness on pure red/green/blue/white/black patches within float tolerance; Method A `avg_pool2d` equivalence to manual 4×4 block means.
3. Feature extraction shapes & dtypes: `A_16` `(B,256)`, `A_32` `(B,1024)`, `B_f` `(B,256)`, `B_z` `(B,512)`, `B_k` unit-norm (`||k||₂ ≈ 1` within `1e-5`) and float32 everywhere.
4. Expected normalization: `f_tilde` bounded in `[-5, 5]`; probe feature standardization uses training mean/std only (mutating validation/test feature scales leaves standardization transform unchanged).
5. Deterministic behavior: two fresh lens fits on identical training records yield identical `lens_sha256`; two `encode_episode` calls yield bit-identical outputs; `state_dict`/`load_state_dict` round-trip via `torch.save`/`torch.load(..., weights_only=True)` produces identical `z`.
6. Spatial pooling (Stage 2): `C_4x4_disjoint` has exact specified disjoint partitions with zero shared patch indices; output shapes `(64, 256, 1024)` match config.
7. Temporal history handling & no future leakage (Stage 3): perturbing future frames `o_{t+1} ...` never changes `z_t`; perturbing `o_{t-1}` never changes strictly single-frame `A_16` or `B_f` outputs, and does change `B_z` / `D` as expected; episode boundary reset gives `Δf = 0` at `step_in_episode = 0` and never borrows previous episode's last frame; velocity targets `vx_t` computed from `pos_t - pos_{t-1}` unchanged when `next_obs` is modified.
8. Missing/invalid observations: `history=None` on single-frame encoder works; `D` with incomplete history at episode start uses declared episode-start handling and `vel_valid`/history-sufficient mask excludes `step_in_episode < 3` from H3 scoring.
9. Experience construction & ground-truth separation: `data.npz` keys contain only experience fields (`obs, action, reward, next_obs, terminated, truncated, episode_id, step_in_episode`) — no `x, y, ball, ram` keys; `labels.npz` separate file; `perception/representations.py` and `interface.py` never import `labels`, `ale_py`, or `gymnasium` (static source token scan test).
10. Split & test-freeze integrity: episode IDs in train/val/test pairwise disjoint with union equal to dataset episodes; every frame's `episode_id` belongs to exactly one split; split manifest hash recorded in run manifest and asserted unchanged at evaluation time.
11. One-stream online & live-visualizer integrity (before Stage 4 online runs): `snapshot_for_eval()` evaluation leaves training agent's memory table (`keys`, `Q`, `size`, RNG states) bit-identical; online loop code never opens `labels.npz` or dataset split files; live visualizer reads only run-dir frames/logs and renders real logged observations (no hardcoded or simulated arrays).

---

## 6. Reproducibility commands (to be executed in Stages 1–3; none exist yet at Stage 0)

Exact commands (run from repo root; `.venv-gym` for collection because `gymnasium`/`ale_py` live there, `.venv` for torch encoding/probes):

```bash
# 0. Unit & leakage tests (agent venv — encoders/probes never import gymnasium)
.venv/bin/python -m pytest tests -q

# 1. Collect dataset (train/val/test episodes + separate labels.npz + splits.json + manifest)
#    --allow-collector-ram-labels is explicit: RAM read ONLY in collect_dataset.py label writer
.venv-gym/bin/python -m perception.collect_dataset \
  --config configs/perception/p1_default.yaml \
  --out-dir results/perception/dataset_v1

# 2. Validate dataset & labels (pixel-vs-RAM cross-check, split disjointness, velocity mask checks)
.venv/bin/python -m perception.collect_dataset --validate-only \
  --dataset-dir results/perception/dataset_v1

# 3. Run offline experiments (frozen test evaluation once per stage after stage pre-commit)
.venv/bin/python -m perception.run_offline --experiment p1_1 --dataset-dir results/perception/dataset_v1
.venv/bin/python -m perception.run_offline --experiment p1_2 --dataset-dir results/perception/dataset_v1
.venv/bin/python -m perception.run_offline --experiment p1_3 --dataset-dir results/perception/dataset_v1
.venv/bin/python -m perception.run_offline --experiment p1_4 --dataset-dir results/perception/dataset_v1
.venv/bin/python -m perception.run_offline --experiment p1_5 --dataset-dir results/perception/dataset_v1

# 4. Stage 4 — MFEC on Pong validator (run ONLY after Stages 1-3 pass and researcher approves):
#    (a) validation-only tuning of the 4 pre-declared (merge_dist, sigma_k) candidates on seeds {101,102}
.venv/bin/python -m perception.run_mfec_eval --mode select_validation \
  --config configs/perception/mfec_stage4.yaml \
  --out-dir results/perception/mfec_validation
#    (b) commit generated per-arm frozen configs to configs/perception/mfec_frozen_<arm>.yaml, record SHA-256s,
#        then run frozen test seeds [0,1,2,3,4] once:
.venv/bin/python -m perception.run_mfec_eval --mode test_frozen \
  --config configs/perception/mfec_stage4_frozen_index.yaml \
  --out-dir results/perception/mfec_test
```

## Negative & Null Results

None yet — this is a Stage 0 pre-registration. Negative and null results from experiments will be recorded verbatim in `docs/research/P1_RESULTS.md` and never removed or replaced by easier re-runs without disclosure.

## Limitations

- Pre-declared non-inferiority margin `τ_pos = 2.0` px is grounded in physical sprite sizes (~5 px paddle height, ~1.5 px ball width, ~1.6–2.4 px step motion) measured at Stage 0; it is still an operational choice, and we commit to reporting full MAE/RMSE/NRMSE/R² and confidence intervals alongside every pass/fail verdict so readers can judge practical significance themselves.
- Position targets use linear mapping from ALE RAM registers calibrated on training frames; ball `x` quantization in RAM is 1 native pixel (`~0.4` px in 64×64), which sets a natural quantization floor far below `τ_pos`.
- `n=36` independent held-out test episodes gives reasonable paired bootstrap precision for large differences, but small (~1–2% relative) differences may remain inconclusive — we report inconclusive CIs honestly instead of forcing conclusions.

## Layman's terms (plain-English summary)

- This protocol is our pre-registered "rules of the game" for testing GAR's vision before we collect data or see any test results. It is saved so we can't move the goalposts later.
- **What we test:** five questions — (1) does GAR's compressed lens keep enough position information compared to plain shrunk-down pixels, (2) do different spatial grids help, (3) does remembering the last few frames help tell which way and how fast the ball is moving, (4) can we predict where the ball and paddles will be next when we take an action (scored against real physical positions, never against each encoder's own private numbers), and (5) does the vision stay steady when brightness/contrast changes while still reacting when the game state really changes?
- **How we keep it honest:** we collect 112 complete Pong episodes played under three different styles of play (pure random, paddle-chasing ball, and long action sweeps). Whole episodes are locked into training (60), practice-validation (16), and never-touched test (36) buckets by completely separate random seeds — no neighboring frames from one game ever end up in both training and testing. Vision methods only see image files; the answer key lives in a separate file they aren't allowed to open.
- **How scoring works:** we use simple direct-solve math models (linear and fixed random-feature nonlinear models — zero backpropagation) with matching sizes across methods. Position accuracy is measured in pixels on our 64×64 image, and our non-inferiority tolerance is 2.0 pixels — grounded in the paddle being ~5 pixels tall and the ball ~1.5 pixels wide. If the confidence range straddles that boundary, we report "inconclusive / trade-off" rather than forcing a win. Uncertainty is computed by resampling whole test episodes (never pretending 50,000 frames from the same game are 50,000 independent samples).
- **What comes next:** stop at Stage 0 so you can review the audit, blueprint, and protocol. Once you approve, we do Stage 1 only — build the dataset and run Experiment P1.1 (raw pixels vs existing Sensory Lens) — and bring you those real results before touching spatial, temporal, or downstream agent work.

---

## Pre-fit clarification recorded before any real-data `fit-select` (and before any Test access)

Committed before fitting any real P1 model or touching Test rows:
1. **Lambda selection metric:** for each `(method, probe_kind, target)` independently, `lambda_rel ∈ {0.01, 0.1, 1.0, 10.0}` is chosen by lowest **validation MAE** for position/separation regression targets and highest **validation accuracy** for `ball_present` classification (ties broken toward smaller `lambda_rel`). Selected probes remain fitted on **Train only** (never refitted on Train+Validation).
2. **RFF probe input geometry:** input features are standardized using Train mean/std before applying fixed `W_r` (`N(0, 1/d_in)` entries, seed `20261228`) and `b_r ~ N(0,1)`. Exact unpenalized-intercept ridge centers BOTH basis and targets on Train means: `Phi_c = Phi - mean_train(Phi)`, solving `(Phi_c^T Phi_c + lambda_rel*N_train I) W = Phi_c^T (Y - mean_train(Y))` and predicting `(Phi - mean_train(Phi)) W + mean_train(Y)`. (An earlier pre-freeze scratch run omitted `basis_mean` centering on non-negative ReLU features and was discarded without ever reading Test; unit test `test_ridge_probe_unpenalized_intercept_shift_invariance` now guards exact shift invariance.) `head_param_count` reported as `(basis_dim + 1) * n_targets`.
3. **Score labels:** `agent_score` and `cpu_score` are exact cumulative `+1` and `-1` rewards strictly before step `t` (avoiding any BCD byte ambiguity in RAM score registers).
4. **Ball position mask:** `ball_x`, `ball_y`, and `separation_y = |ball_y - our_paddle_y|` are scored on `ball_present` (`RAM[11] == 0`) frames; both paddle positions and `ball_present` classification are scored on all frames. Pong's ball can touch top/bottom wall edges while still in play; we do **not** exclude wall-touching ball positions from scoring.
5. **Explicit H1 decision rules (also serialized in `P1_1_FROZEN_CONFIG.json`):** applied separately for `linear` and `rff_512` probes over the 4 position targets `{ball_x, ball_y, our_paddle_y, cpu_paddle_y}` with `tau_pos = 2.0` px:
   - **Supported:** all four paired 95% CI upper bounds of `(B_f − A_32)` and of `(B_f − A_16)` are `< 2.0` px (and `dim B_f = 256 < 1024`).
   - **Falsified:** macro-episode mean-position MAE paired difference `(B_f − A_16)` has CI95 lower bound `> 2.0` px, or all four individual position differences vs `A_16` have CI95 lower bounds `> 2.0` px.
   - **Partially supported / trade-off:** non-inferiority fails on ≥1 target whose point difference is `>= 2.0` px (without meeting Falsified).
   - **Inconclusive:** failing non-inferiority targets all have CIs straddling `2.0` px from below (point difference `< 2.0` px) without meeting trade-off.
6. **Validation boundary adjustment of λ grid (recorded before freeze, Test still untouched):** on the first clean Validation-only `fit-select` run, `lambda_rel = 0.01` (the minimum of `{0.01, 0.1, 1, 10}`) was selected by validation MAE on **all 30 (method, target)** combinations — a lower-boundary hit indicating over-regularization of high-frequency spatial detail (the ball is ~1.5 px wide). Under standard "tune on validation only, freeze before test" rules, the selection grid is extended downward to a **strict superset `{1e-4, 1e-3, 0.01, 0.1, 1, 10}`** with the same selection metric and same Train-only fitting. Frozen `P1_1_FROZEN_CONFIG.json` records `lambda_grid_validation` validation MAE at every candidate point. Test is never read during this adjustment and is evaluated exactly once after the frozen config is committed and pushed.
