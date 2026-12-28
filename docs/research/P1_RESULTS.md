# P1 Results — Perception Research Milestone

**Current status: Stopped at Stage 2 review gate (P1.1 and P1.2 both complete and pushed to GitHub).**
- **Part I — Experiment P1.1 (Raw pixels vs. existing Sensory Lens, H1):** `Falsified` on both linear and nonlinear probes. Filter bank `lens_sha256 = effe24b2…`.
- **Part II — Experiment P1.2 (Spatial organization and pooling, H2):** Pre-registered H2 verdict **`Null`** (dimension-matched 256-d contrast `C_4x4_disjoint` vs `B_f` is `Not supported` on both primary probes). Pre-declared secondary findings: finer spatial bins `C_8x8` (1024-d) cut linear `ball_x` error from `8.03` to `3.70` px and beat raw pixels on linear paddle localization (`1.58` vs `1.74` px), while the secondary non-backprop cosine k-NN probe on `C_8x8` achieves **sub-pixel ball localization on held-out Test** (`ball_x` MAE `0.422` px, `ball_y` MAE `0.147` px). See Part II below.

**Milestone:** P1 — Perception: Transforming Raw Experience into Useful State Representations.
**Completed experiment:** **P1.1 (Raw Pixels vs. Existing GAR Sensory Lens)** — Stage 1.
**Status:** Stage 1 complete. **Stopped at the Stage 1 research gate** for researcher review before starting P1.2, temporal experiments (P1.3), robustness (P1.4), prediction (P1.5), or downstream MFEC agents (P1.6).
**Baseline preservation:** GAR-1 (`gar/core/`), `configs/gar1_default.yaml`, `environments/`, and historical Phase A/B/C negative results (including Phase C H1 and H2 falsification and their kill rules) are **completely unchanged**. P1.1 used isolated code in `perception/` and `experiments/p1/`.

---

## Part I — Experiment P1.1: Raw Pixels vs. Existing Sensory Lens (Stage 1)

## 1. Headline result — H1 is **Falsified** on held-out Pong data

**The existing GAR-1 Sensory Lens (`B_f`, its single-frame `f_tilde` features, 256-d) loses far more position information than simply average-pooling raw grayscale pixels to the exact same 256 numbers (`A_16`).** This holds on both the pre-registered **linear ridge probe (primary)** and the **random-ReLU nonlinear ridge probe (co-primary)**, using our pre-registered `τ_pos = 2.0` pixel non-inferiority tolerance on the 36 held-out test episodes.

- **Linear probe, size-matched (256-d vs 256-d, both 1,024 bytes in float32):**
  - Mean of the four position MAEs (`ball_x, ball_y, our_paddle_y, cpu_paddle_y`): **`A_16` = 2.02 px** vs **`B_f` = 4.99 px** (lens error is **2.47× higher** on identical feature dimensionality).
  - `B_f` exceeds `τ_pos = 2.0` px on **3 of 4 position targets** with the entire 95% episode-cluster bootstrap CI above `2.0` px: `ball_x` difference **`+6.07` px** [95% CI `+5.74` to `+6.33`], `our_paddle_y` **`+2.60` px** [`+2.33, +2.93`], `cpu_paddle_y` **`+2.25` px** [`+2.16, +2.34`]. Only `ball_y` passes non-inferiority (`+0.96` px [`+0.87, +1.04`]).
  - Ball horizontal position: **`B_f` linear R² = 0.460** (MAE `8.03` px) vs **`A_16` linear R² = 0.937** (MAE `1.95` px). Nearly half of the variance of ball horizontal position in 64-pixel image coordinates is not linearly accessible in the lens features.
- **Linear probe vs higher-resolution raw baseline (`A_32`, 1024-d):** `B_f` fails non-inferiority on `ball_x` (`8.03` vs `1.38` px), `our_paddle_y` (`5.79` vs `1.74` px), and `cpu_paddle_y` (`3.95` vs `1.45` px). Even though `B_f` uses 4× fewer numbers than `A_32`, comparing at **equal dimension (`A_16`)** is even more damaging to the lens.
- **Nonlinear probe (`rff_512`, H=512): also Falsified vs size-matched `A_16`** (`B_f` mean position MAE `5.31` px vs `A_16` `2.77` px; `ball_x` difference `+4.83` px CI [`+4.59, +5.01`] and `our_paddle_y` difference `+2.59` px CI [`+2.23, +3.01`] exceed `2.0` px). Note: `rff_512` passed non-inferiority against `A_32` only because `A_32`'s 512-unit random-ReLU readout is itself bottlenecked (`A_32` `rff_512` mean MAE `5.42` vs its linear `1.38`); this does **not** rescue `B_f`.
- **Cost is worse too:** at identical 256-d output size, `B_f` has median online `process()` latency **`0.673 ms`** vs **`0.239 ms`** for `A_16` (about **2.8× slower** and ~1,293 vs ~3,572 states/sec for single-frame `process()` calls from Python).
- **Test-set purity:** frozen config (`P1_1_FROZEN_CONFIG.json`, SHA-256 `cf0a9e961194c8a30ca8d788af1e84a419c9cf5ed1746aab15245425f89a6030`) was **committed and pushed to GitHub at commit `ebcbf4e77553d884d0c613687a4de2420c30ecfa` before `evaluate-test` ever loaded a Test observation**. `evaluate-test` ran **once** on that exact commit (clean `git status`, SHA-256 checks of dataset, splits, lens, and probe weights enforced in code) in **86.73 seconds**.

**This result does not reverse or weaken any prior negative result:** it is independent evidence explaining *one likely reason* why GAR-1's Rule Book struggled on raw Pong — its input features `z_t` (built on `f_tilde`) are far worse at locating objects in the image than a trivial 16×16 average-pooled pixel grid.

---

## 2. Provenance, data splits, ground-truth labels, and freeze gates

### Dataset provenance
- **Environment:** `ALE/Pong-v5` (`ale_py 0.12.1`, `gymnasium 1.4.0`), `frameskip=1`, `repeat_action_probability=0.0`, custom `frame_skip = 4` wrapper with `frame_skip=4` raw frames per decision (`rgb_source="obs"`, PIL bilinear resize to `64×64`, elementwise max-pool of luminance over the last 2 of 4 executed frames stacked into 3 channels — exact production agent pixels).
- **Size:** **112 complete episodes, 168,348 decision transitions** (671,076+ raw frames advanced). Split **strictly by whole episode** with disjoint environment seed blocks and disjoint `episode_id` sets:
  - **Train:** 60 episodes (`id 0..59`, env reset seeds `50,000..50,059`), **90,940 transitions**.
  - **Validation:** 16 episodes (`id 60..75`, env reset seeds `60,000..60,015`), **22,838 transitions**.
  - **Test (held-out):** 36 episodes (`id 76..111`, env reset seeds `70,000..70,035`), **54,570 transitions**.
- **Collection policies (all 3 present in every split; test has 12 of each):**
  1. `random_uniform` — uniform over `{0,1,2,3}` (`PCG64(200,000,000 + env_seed)`).
  2. `ball_tracker_noisy` — scorer-side collection policy reading RAM `[54]` (ball y) and `[51]` (our paddle y) solely to steer paddle tracking with deadband 4 native px (`2` UP / `3` DOWN / `0` NOOP) plus `eps_noise ∈ {0.05, 0.15}` random replacement. Produces long rallies and paddle contacts. **This policy code lives only in `perception/collect_dataset.py`, never in encoders or agents.**
  3. `sweep_hold_mix` — bouts holding a random action for `L ~ UniformInt[8, 40]` decisions mixed with 25% tracker bouts to cover extreme paddle positions.
- **SHA-256 checksums (recorded in `results/p1/dataset/manifest.json` and frozen config):**
  - `data.npz` (only 8 experience keys `obs, next_obs, action, reward, terminated, truncated, episode_id, step_in_episode`): `adff39e02308b88a39224c8ff58e1e30565dd978c67e3861f58e892282784c7b` (4.14 GB).
  - `labels.npz` (**separate file**, ground-truth positions, scores, serve timer, pixel cross-check centroids): `771fe108b027199f8fd821e4aa7ecac851b291687b940261fa82ea05ff27c9c4`.
  - `splits.json`: `dfc0c491f9e97bff21c80bab3e67562b073bbe8553a11113d9dc973852f33c51`.

### Ground-truth labels (evaluation-only sidecar, cross-verified against pixels)
- `ball_x` and `ball_y` computed from ALE RAM bytes `RAM[49]` and `RAM[54]` via linear coefficients **fitted on Train-only calibration frames against independent native pixel sprite centroids** (`slope ≈ 1.000`, intercepts `-48.50` and `-12.53` native pixels; calibration MAE `0.0002` and `0.1099` native px), then mapped to `64×64` pixel-center coordinates.
- Paddles: on unclipped frames (69.9% our paddle, 82.6% CPU paddle) the label is the **exact measured native sprite pixel-row centroid** (`0.00` native px residual against pixel detector); on wall-clipped frames it falls back to the Train-calibrated RAM affine (`RAM[50]` CPU / `RAM[51]` ours — RAM register steps by 2 scanlines on `RAM[51]`).
- `ball_present = (serve_timer RAM[11] == 0)` — **independently cross-checked against visible white ball sprite pixels on screen: 99.04% agreement on Validation and 98.92% overall** (above the pre-registered `≥ 98%` gate). All `ball_present=True` frames have the ball visible on screen; when a ball touches the top/bottom wall, it remains a valid `ball_present` position target (never excluded).
- Score labels come from exact cumulative `+1` / `-1` rewards, never raw BCD bytes.

### Lens fitting provenance (explicit disclosure)
- `SensoryLens` used `configs/gar1_default.yaml` `lens` settings unmodified (`image_size=64, patch_size=8, stride=4, n_static=8, n_dyn=8, use_ctrl_filters=false, use_rhythm_traces=false, use_cycle_tags=false`, `freeze_clip=5.0`).
- Fitted with stock `SensoryLens.freeze_from_grays` on the **first 2,000 Train transitions** in ascending `episode_id` order: episodes `0` (`random_uniform`, 913 transitions) and the first 1,087 transitions of episode `1` (`ball_tracker_noisy`). Thus this lens's filter bank differs from Phase C's (which fit on 2,000 uniform-random shared warm-up transitions) — both lens hashes are reported distinctly and P1.1 does **not** reuse Phase C's cached lens.

### Anti-leakage and evaluation gates verified
- `perception/interface.py` and `perception/representations.py` contain **no** occurrences of `labels`, `ale_py`, `gymnasium`, `import gym`, `getRAM`, `x_pos`, `y_pos` (case-insensitive automated source scan test), and their `process` methods accept **only** `(observation, history)`.
- Prefix invariance test proves `encode_episode(frames[:t+1]) == encode_episode(frames)[:t+1]` — **zero future-frame dependence**.
- Episode boundary test proves `B_f` is invariant to history and `B_z` resets `Δf = 0` at episode start (never borrows the previous episode's last frame).
- Standardization, RFF projections, ridge weights, and `λ` selection used Train and Validation only; `evaluate-test` loads serialized frozen probe weights (`torch.load(..., weights_only=True)`) and runs `predict` only.

---

## 3. Methods evaluated in P1.1

| Name | Definition | Dim | History used | Role in H1 |
|---|---|---:|---|---|
| `A_16` | `rgb_to_gray` → `4×4` non-overlapping average pool (`16×16`) flattened | 256 | None (pure single frame) | Size-matched raw baseline (primary) |
| `A_32` | `rgb_to_gray` → `2×2` non-overlapping average pool (`32×32`) flattened | 1024 | None (pure single frame) | Higher-resolution raw reference (primary comparator) |
| `B_f` | Stock frozen `SensoryLens.f_tilde` (16 filters × `4×4` spatial pooling of 8×8 patch responses, standardized on Train warm-up, clipped `[-5,5]`) | 256 | None (pure single frame) | Existing GAR Sensory Lens under test (primary) |
| `B_z` | `z_t = [f_tilde_t, f_tilde_t − f_tilde_{t-1}]` via stock `build_z` semantics | 512 | Previous frame within episode (`Δf`) | Secondary — **contains motion delta `Δf`**, not a pure single-frame method |
| `B_k` | Unit-normalized `z_t` lookup key (`k_t`, stock `build_key` with rhythm/cycle tags off) | 512 | Previous frame within episode | Secondary lookup-key reference (what MFEC used) |

**Evaluation probes (zero backpropagation, closed-form solve on GPU):**
- **Linear ridge:** input standardized on Train mean/std, ridge solved on centered targets with unpenalized intercept (`alpha = lambda_rel * N_train`), `head_param_count = dim + 1` per target (`257` for 256-d).
- **Nonlinear random-ReLU ridge (`rff`):** Train-standardized input projected through a **fixed, frozen** random matrix `W_r` (`N(0, 1/d_in)`, seeded `20261228`) and bias `b_r ~ N(0,1)`, followed by `relu`, then centered ridge on the ReLU basis with unpenalized intercept. Identical `H_probe = 512` hidden units (`513` head params per target) for every representation in primary comparison; `H_probe = 128` (`129` params) reported as capacity sensitivity. (Note: for `A_32` with `d_in = 1024 > H_probe = 512`, 512 random features form a narrower subspace than the 1024 linear features — explained below when interpreting nonlinear results.)
- **Validation `λ_rel` selection:** from `{1e-4, 1e-3, 0.01, 0.1, 1, 10}` (see pre-registered validation-only boundary extension below), selected per target on **Validation** by lowest MAE (regression) or highest accuracy (`ball_present` classification). Selected probes were **not** refitted on Train+Validation — kept Train-fitted.

---

## 4. Complete result tables (machine-rendered from logged JSON)

### Dataset and split summary

| Split | Episodes | Env reset seeds | Policies (random / tracker / sweep) |
|---|---:|---|---|
| `train` | 60 (90,940 transitions) | `50000..50059` | 20 / 20 / 20 |
| `validation` | 16 (22,838 transitions) | `60000..60015` | 6 / 5 / 5 |
| `test` | 36 (54,570 transitions) | `70000..70035` | 12 / 12 / 12 |
| **Total** | **112 episodes (168,348 transitions)** | disjoint blocks | all three policies in every split |

**Label quality checks (all 20 automated dataset checks passed):**

| Check | Measured value | Pre-registered threshold |
|---|---|---|
| `ball_present` vs independent pixel detector agreement (validation / all) | 0.99041 / 0.98917 | ≥ 0.98 |
| Validation ball label vs pixel sprite centroid median error | median |dx|=0.0000 native px, |dy|=0.0571 native px (n=17636) | median < 1.0 native px |
| Validation our-paddle label median error | median |dy|=0.0000 native px | median < 1.0 native px |
| Max causal velocity on valid in-play frames | max |vx|=4.80, max |vy|=3.96 px per decision interval on vel_valid frames | no serve teleports (<20 px) |
| Train-only label calibration MAE (native px): `ball_x`, `ball_y`, `our_paddle_y`, `cpu_paddle_y` | 0.0002, 0.1099 (wall-occluded estimate only used where RAM mapping applied; unclipped paddles use exact sprite pixels), 0.4985 RAM-only / **0.000** on pixel-centroid frames, 4.38e-14 | < 0.5–0.6 native px |

### Validation-only selection summary (selected on Validation episodes 60..75, before Test was touched)

| Method | Dim | Probe | Sel. λ (`ball_x`/`ball_y`/`paddle_y`) | Val MAE `ball_x` | Val MAE `ball_y` | Val MAE `our_paddle_y` | Val MAE `cpu_paddle_y` | Val `ball_present` acc |
|---|---:|---|---|---:|---:|---:|---:|---:|
| `A_16` | 256 | linear | 0.001 / 0.01 / 0.0001 | 1.898 | 1.177 | 3.201 | 1.662 | 96.9% |
| `A_16` | 256 | rff-512 | 0.0001 / 0.0001 / 0.0001 | 2.708 | 1.493 | 3.697 | 2.948 | 97.8% |
| `B_f` | 256 | linear | 0.0001 / 0.001 / 0.01 | 7.808 | 2.117 | 5.784 | 3.889 | 86.6% |
| `B_f` | 256 | rff-512 | 0.001 / 0.001 / 0.01 | 7.377 | 2.620 | 6.268 | 4.567 | 95.7% |
| `B_z` | 512 | linear | 0.0001 / 0.0001 / 0.0001 | 6.077 | 1.833 | 4.509 | 3.060 | 89.2% |
| `B_z` | 512 | rff-512 | 0.0001 / 0.0001 / 0.01 | 7.537 | 3.177 | 6.647 | 5.196 | 96.2% |
| `B_k` | 512 | linear | 0.0001 / 0.0001 / 0.001 | 5.859 | 1.894 | 4.976 | 2.471 | 94.0% |
| `B_k` | 512 | rff-512 | 0.0001 / 0.0001 / 0.01 | 6.876 | 2.963 | 6.352 | 4.049 | 93.8% |
| `A_32` | 1024 | linear | 0.001 / 0.001 / 0.001 | 1.293 | 0.912 | 1.734 | 1.396 | 98.9% |
| `A_32` | 1024 | rff-512 | 0.0001 / 0.0001 / 0.0001 | 6.373 | 3.368 | 5.778 | 5.714 | 97.9% |

### Held-out Test position estimation — Linear ridge probe (primary)

All values measured in **64×64 observation pixels**. Position targets `ball_x, ball_y` scored on `ball_present` frames; paddles on all frames. 95% CIs from 10,000 episode-cluster bootstrap resamples over 36 unseen episodes.

| Method | Dim | `ball_x` MAE [95% CI] | `ball_y` MAE [95% CI] | `our_paddle_y` MAE [95% CI] | `cpu_paddle_y` MAE [95% CI] | Mean pos. MAE | Head params/target |
|---|---:|---|---|---|---|---:|---:|
| `A_16` | 256 | **1.95** [1.86, 2.02] | **1.22** [1.16, 1.27] | **3.20** [3.04, 3.40] | **1.71** [1.65, 1.77] | 2.02 | 257 |
| `B_f` | 256 | **8.03** [7.61, 8.33] | **2.18** [2.04, 2.29] | **5.79** [5.39, 6.29] | **3.95** [3.83, 4.08] | 4.99 | 257 |
| `A_32` | 1024 | **1.38** [1.28, 1.47] | **0.96** [0.88, 1.02] | **1.74** [1.68, 1.80] | **1.45** [1.40, 1.50] | 1.38 | 1,025 |
| `B_z` | 512 | **6.30** [5.85, 6.64] | **1.93** [1.77, 2.05] | **4.51** [4.33, 4.73] | **3.14** [3.03, 3.26] | 3.97 | 513 |
| `B_k` | 512 | **6.04** [5.59, 6.38] | **1.98** [1.83, 2.10] | **5.04** [4.41, 5.85] | **2.56** [2.47, 2.65] | 3.91 | 513 |

**Held-out R² and train-std-normalized RMSE (linear):**

| Method | `ball_x` R² / NRMSE | `ball_y` R² / NRMSE | `our_paddle_y` R² / NRMSE | `cpu_paddle_y` R² / NRMSE | `separation_y` MAE |
|---|---|---|---|---|---:|
| `A_16` | 0.937 / 0.251 | 0.983 / 0.127 | 0.934 / 0.257 | 0.970 / 0.173 | 6.17 |
| `B_f` | 0.460 / 0.736 | 0.947 / 0.226 | 0.804 / 0.442 | 0.852 / 0.382 | 6.19 |
| `A_32` | 0.851 / 0.387 | 0.987 / 0.113 | 0.975 / 0.156 | 0.981 / 0.136 | 5.69 |
| `B_z` | 0.627 / 0.612 | 0.960 / 0.198 | 0.883 / 0.341 | 0.911 / 0.297 | 5.84 |
| `B_k` | 0.653 / 0.590 | 0.959 / 0.201 | 0.826 / 0.417 | 0.944 / 0.236 | 5.90 |

**`ball_present` classification on all held-out test frames (linear):**

| Method | Accuracy [95% CI] | Macro-F1 |
|---|---|---|
| `A_16` | 97.01% [96.39%, 97.48%] | 0.957 |
| `B_f` | 87.31% [84.98%, 89.08%] | 0.776 |
| `A_32` | 98.85% [98.66%, 99.01%] | 0.983 |
| `B_z` | 89.63% [87.94%, 90.94%] | 0.827 |
| `B_k` | 93.84% [92.86%, 94.61%] | 0.904 |

### Held-out Test position estimation — Nonlinear random-ReLU ridge probe, H=512 (co-primary)

All values measured in **64×64 observation pixels**. Position targets `ball_x, ball_y` scored on `ball_present` frames; paddles on all frames. 95% CIs from 10,000 episode-cluster bootstrap resamples over 36 unseen episodes.

| Method | Dim | `ball_x` MAE [95% CI] | `ball_y` MAE [95% CI] | `our_paddle_y` MAE [95% CI] | `cpu_paddle_y` MAE [95% CI] | Mean pos. MAE | Head params/target |
|---|---:|---|---|---|---|---:|---:|
| `A_16` | 256 | **2.77** [2.69, 2.83] | **1.57** [1.52, 1.60] | **3.75** [3.57, 3.98] | **3.00** [2.94, 3.07] | 2.77 | 513 |
| `B_f` | 256 | **7.60** [7.30, 7.83] | **2.68** [2.61, 2.74] | **6.32** [5.82, 6.97] | **4.62** [4.47, 4.81] | 5.31 | 513 |
| `A_32` | 1024 | **6.61** [6.22, 6.92] | **3.45** [3.30, 3.57] | **5.90** [5.65, 6.21] | **5.73** [5.56, 5.95] | 5.42 | 513 |
| `B_z` | 512 | **7.70** [7.35, 7.95] | **3.26** [3.13, 3.36] | **6.68** [6.15, 7.35] | **5.27** [5.15, 5.41] | 5.73 | 513 |
| `B_k` | 512 | **7.08** [6.70, 7.35] | **3.06** [2.93, 3.17] | **6.48** [5.90, 7.23] | **4.14** [4.03, 4.25] | 5.19 | 513 |

**Held-out R² and train-std-normalized RMSE (rff_512):**

| Method | `ball_x` R² / NRMSE | `ball_y` R² / NRMSE | `our_paddle_y` R² / NRMSE | `cpu_paddle_y` R² / NRMSE | `separation_y` MAE |
|---|---|---|---|---|---:|
| `A_16` | 0.915 / 0.293 | 0.969 / 0.174 | 0.916 / 0.290 | 0.938 / 0.248 | 5.63 |
| `B_f` | 0.517 / 0.696 | 0.930 / 0.262 | 0.763 / 0.486 | 0.829 / 0.411 | 5.98 |
| `A_32` | 0.424 / 0.760 | 0.745 / 0.498 | 0.788 / 0.460 | 0.762 / 0.485 | 6.52 |
| `B_z` | 0.526 / 0.690 | 0.897 / 0.318 | 0.738 / 0.511 | 0.798 / 0.447 | 6.32 |
| `B_k` | 0.593 / 0.639 | 0.911 / 0.295 | 0.738 / 0.511 | 0.875 / 0.351 | 6.31 |

**`ball_present` classification on all held-out test frames (rff_512):**

| Method | Accuracy [95% CI] | Macro-F1 |
|---|---|---|
| `A_16` | 97.60% [97.17%, 97.95%] | 0.965 |
| `B_f` | 95.44% [94.84%, 95.91%] | 0.931 |
| `A_32` | 97.85% [97.52%, 98.10%] | 0.969 |
| `B_z` | 95.87% [95.44%, 96.22%] | 0.938 |
| `B_k` | 93.89% [92.91%, 94.63%] | 0.904 |

### Paired H1 non-inferiority comparisons (`MAE(B_f) − MAE(comparator)`, negative = `B_f` better)

Non-inferiority passes when the **95% CI upper bound is below `τ_pos = 2.0` px**.


**Probe: `linear`**

| Comparison | Target | Mean diff (px) | 95% CI (px) | Upper CI < 2.0 px? |
|---|---|---:|---|---|
| B_f − A_32 (4× smaller) | `ball_x` | +6.637 | [+6.318, +6.884] | ❌ no |
| B_f − A_32 (4× smaller) | `ball_y` | +1.221 | [+1.143, +1.284] | ✅ yes |
| B_f − A_32 (4× smaller) | `our_paddle_y` | +4.064 | [+3.605, +4.609] | ❌ no |
| B_f − A_32 (4× smaller) | `cpu_paddle_y` | +2.508 | [+2.397, +2.622] | ❌ no |
| B_f − A_32 (4× smaller) | `separation_y` | +0.501 | [+0.379, +0.598] | ✅ yes |
| B_f − A_16 (size-matched) | `ball_x` | +6.067 | [+5.735, +6.325] | ❌ no |
| B_f − A_16 (size-matched) | `ball_y` | +0.962 | [+0.871, +1.036] | ✅ yes |
| B_f − A_16 (size-matched) | `our_paddle_y` | +2.600 | [+2.328, +2.926] | ❌ no |
| B_f − A_16 (size-matched) | `cpu_paddle_y` | +2.248 | [+2.160, +2.340] | ❌ no |
| B_f − A_16 (size-matched) | `separation_y` | +0.023 | [-0.130, +0.164] | ✅ yes |

**Probe: `rff_512`**

| Comparison | Target | Mean diff (px) | 95% CI (px) | Upper CI < 2.0 px? |
|---|---|---:|---|---|
| B_f − A_32 (4× smaller) | `ball_x` | +0.996 | [+0.837, +1.151] | ✅ yes |
| B_f − A_32 (4× smaller) | `ball_y` | -0.765 | [-0.864, -0.666] | ✅ yes |
| B_f − A_32 (4× smaller) | `our_paddle_y` | +0.431 | [+0.101, +0.820] | ✅ yes |
| B_f − A_32 (4× smaller) | `cpu_paddle_y` | -1.114 | [-1.199, -1.028] | ✅ yes |
| B_f − A_32 (4× smaller) | `separation_y` | -0.538 | [-0.752, -0.358] | ✅ yes |
| B_f − A_16 (size-matched) | `ball_x` | +4.829 | [+4.593, +5.012] | ❌ no |
| B_f − A_16 (size-matched) | `ball_y` | +1.113 | [+1.069, +1.150] | ✅ yes |
| B_f − A_16 (size-matched) | `our_paddle_y` | +2.585 | [+2.227, +3.007] | ❌ no |
| B_f − A_16 (size-matched) | `cpu_paddle_y` | +1.628 | [+1.510, +1.767] | ✅ yes |
| B_f − A_16 (size-matched) | `separation_y` | +0.347 | [+0.179, +0.499] | ✅ yes |

### Secondary lookup-key & motion-augmented lens variants (`B_z`, `B_k`)

`B_z` contains explicit frame-to-frame difference `Δf`, so it is **not** part of pure single-frame H1. Reported for completeness.

| Comparison (linear probe) | Target | Mean diff (px) | 95% CI (px) |
|---|---|---:|---|
| B_z (with Δf) − A_32 | `ball_x` | +4.910 | [+4.559, +5.193] |
| B_z (with Δf) − A_32 | `ball_y` | +0.964 | [+0.875, +1.034] |
| B_z (with Δf) − A_32 | `our_paddle_y` | +2.769 | [+2.544, +3.039] |
| B_z (with Δf) − A_32 | `cpu_paddle_y` | +1.695 | [+1.578, +1.808] |
| B_z (with Δf) − B_f (pure single-frame) | `ball_x` | -1.727 | [-1.797, -1.663] |
| B_z (with Δf) − B_f (pure single-frame) | `ball_y` | -0.257 | [-0.280, -0.235] |
| B_z (with Δf) − B_f (pure single-frame) | `our_paddle_y` | -1.294 | [-1.576, -1.056] |
| B_z (with Δf) − B_f (pure single-frame) | `cpu_paddle_y` | -0.813 | [-0.923, -0.719] |

### Nonlinear capacity sensitivity (`rff_128` vs `rff_512` vs `linear`)

| Method | Mean pos. MAE (linear) | Mean pos. MAE (`rff_128`) | Mean pos. MAE (`rff_512`) |
|---|---:|---:|---:|
| `A_16` | 2.02 | 7.02 | 2.77 |
| `B_f` | 4.99 | 7.57 | 5.31 |
| `A_32` | 1.38 | 8.94 | 5.42 |
| `B_z` | 3.97 | 8.61 | 5.73 |
| `B_k` | 3.91 | 8.31 | 5.19 |

### Representation size, memory, and sequential perception latency (measured on Train stream)

| Method | State dim | Bytes/state (fp32) | Online `process()` median ms | p95 ms | Throughput (states/s) | Linear head params (per target) |
|---|---:|---:|---:|---:|---:|---:|
| `A_16` | 256 | 1,024 B | 0.239 | 0.492 | 3,572 | 257 |
| `B_f` | 256 | 1,024 B | 0.673 | 1.304 | 1,293 | 257 |
| `B_z` | 512 | 2,048 B | 1.061 | 1.802 | 846 | 513 |
| `B_k` | 512 | 2,048 B | 1.112 | 1.921 | 800 | 513 |
| `A_32` | 1024 | 4,096 B | 0.230 | 0.439 | 3,769 | 1,025 |

Peak GPU memory allocated during encoding + training fitting: **58.2 MB**. Lens SHA-256: `effe24b297445f31f2b87ff937e3645c5c67c646e4a0ef8a4e38dd7f8de8cf2c`.

### Pre-registered H1 verdicts (computed by code from frozen rules)

- **`linear`**: **Falsified** — non-inferior to `A_32` on all 4 positions: `False`; non-inferior to `A_16` on all 4 positions: `False`.
- **`rff_512`**: **Falsified** — non-inferior to `A_32` on all 4 positions: `True`; non-inferior to `A_16` on all 4 positions: `False`.

---

## 5. Figures (rendered from real logged results only)

**Held-out position MAE with 95% episode-cluster bootstrap CIs (36 independent test episodes):**

![P1.1 held-out position MAE](figures/p1_1_position_mae.png)

**Representation state dimension vs position MAE, and online `process()` latency on Train stream:**

![P1.1 dimension and latency trade-off](figures/p1_1_dimension_latency_tradeoff.png)

**Predicted vs ground-truth positions on the first 3 held-out test episodes (identically subsampled frames):**
Note how `B_f` (middle column) compresses predictions into coarse horizontal bands and widens the spread far more than `A_16` — direct visual evidence of spatial aliasing/quantization rather than a small uniform offset. `A_32` occasionally produces large outlier predictions on rare edge frames (visible as points far below the diagonal on `ball_y`), which is why its `ball_x` MAE (`1.38`) beats `A_16` (`1.95`) while its R² (`0.851`) is slightly lower than `A_16` (`0.937`).

![P1.1 scatter parity](figures/p1_1_scatter_parity.png)

**Ball presence classification on all held-out test frames (y-axis zoomed to 60–100%):**

![P1.1 ball present accuracy](figures/p1_1_ball_present_accuracy.png)

---

## 6. Scientific interpretation (what is established vs what is hypothesis)

### 6.1 Established by the held-out evidence
1. **Fine horizontal position is lost inside the Lens (`B_f`), even though presence of a ball is partially encoded.** `B_f` recovers `ball_present` at **95.44% accuracy** with a nonlinear probe (vs 97.60% for `A_16`) — so the Lens responds to the ball's presence — yet its **nonlinear** probe still cannot read `ball_x` accurately (`7.60 px` MAE, R² `0.52`) or `our_paddle_y` (`6.32 px` MAE). Because a 512-unit nonlinear readout *cannot* recover exact positions from `B_f` while an *equal-size* raw-pixel vector achieves `2.77 px` / `3.75 px` with the same probe family, this is **information loss in the encoding, not merely non-linearly entangled information**.
2. **Vertical position is much better preserved than horizontal position in `B_f`.** `B_f` `ball_y` MAE is `2.18 px` (linear R² `0.947`) — non-inferior to `A_16` within `2.0` px and non-inferior to `A_32` within `2.0` px (`+1.22` px diff) — whereas `ball_x` MAE is `8.03 px` (R² `0.46`). Both axes pass through the *same* `4×4` adaptive pooling geometry, so the asymmetry must come from **what patterns the PCA/generalized-eigen filters responded to** (`[INFERENCE]` — hypotheses below), not from asymmetric spatial grid shape.
3. **Adding `Δf` (`B_z`) helps linear position readout, but not enough to match raw pixels.** `B_z` (512-d, includes frame difference) reduces linear `ball_x` MAE from `8.03` to `6.30` px (`−1.73` px, CI `[−1.80, −1.66]`) and `our_paddle_y` from `5.79` to `4.51` px vs `B_f`. Yet `B_z` still averages `3.97 px` mean MAE — almost double `A_16`'s `2.02 px`.
4. **Lookup key `B_k` (`k_t`) also lacks fine position linearly, yet earlier MFEC succeeded with it on Pong.** `B_k` linear `ball_x` MAE is `6.04 px` (R² `0.65`), still 3× worse than `A_16` `1.95 px`, and earlier Phase C MFEC using `k_t` keys scored mean greedy return `-18.07` on Pong (vs Random `-20.4`). Taken together, this shows a key lesson for GAR: **nearest-neighbor episodic value lookup (MFEC) can tolerate coarse position blur because it retrieves similar *action-value* neighborhoods, whereas precise transition prediction (Rule Book) and precise control need fine coordinates.** Representation quality for memory lookup and representation quality for dynamics prediction must not be conflated — directly motivating P1.5 (action-conditioned prediction in a common ground-truth target space) and P1.6 (MFEC functional validation).

### 6.2 Candidate mechanisms to test (hypotheses — NOT yet proven; labeled `[INFERENCE]`)
- **`[INFERENCE]` Coarse overlapping `4×4` spatial pooling:** `adaptive_avg_pool2d(15→4)` averages each filter's `15×15` response grid into four ~20-pixel-wide overlapping horizontal cells. A ball is ~1.5 px wide; collapsing its spatial responses into 20-px-wide bins mixes positions across large court regions, consistent with compressed scatter bands and 8-px `ball_x` error. **P1.2 directly tests finer spatial pooling before/alongside this stage.**
- **`[INFERENCE]` Eigenfilter fitting emphasis on large high-contrast structures over tiny moving sprites:** `F` comes from top generalized eigenvectors of `M_0` and `M_delta` accumulated over `2,000` transitions (first 2,000 Train transitions here, ~46% random and ~54% tracker-driven, dominated by large bright wall/border/paddle/score changes and slow paddles). Patch contrast normalization (`p_hat = (p − mean) / (std + 0.1)`) also shrinks the relative weight of high-contrast scenes so a tiny 8-pixel sprite contributes modestly to global covariance compared with large moving paddle bars.
- **`[INFERENCE]` 2-frame luminance max-pool ghosting (`frame_skip=4`):** during fast motion the observation itself overlays ball luminance at two positions from adjacent raw frames inside the 4-frame skip window. That is part of the **real GAR observation stream** (identical for `A_16` and `B_f`), so it cannot explain the *difference* between `A_16` and `B_f` — `A_16` reads the exact same pixels at `1.95 px` MAE — though it sets a ceiling on both (`[INFERENCE]` worth quantifying directly in P1.3 velocity work).

---

## 7. Engineering findings & bugs found and fixed during Stage 1 (documented transparently)

1. **`SensoryLens._as_gray_float` 4D batch gotcha (caught by unit tests before dataset runs):** passing a 4D `uint8` tensor `(B, 64, 64, 3)` into stock `lens.f_tilde` bypasses RGB→gray conversion (it treats non-3D tensors as already grayscale), producing garbage shape errors. `perception/representations.py` explicitly applies `gar.core.adapters.rgb_to_gray` before batch `lens.f_tilde`, and a unit test verifies batched `f_tilde` equals per-frame stock `f_tilde` to `1e-5` and online `process()` matches `encode_episode`. **`gar/` itself was not modified.**
2. **RFF probe unpenalized-intercept centering bug (caught on Validation before freeze; Test untouched):** an initial scratch run on RFF probes omitted centering the non-negative `relu` basis on Train mean while solving against target-centered residuals — inflating RFF error. Fixed `ClosedFormRidgeProbe` to center **both** basis (`Phi - mean_train(Phi)`) and targets on Train means, added `test_ridge_probe_unpenalized_intercept_shift_invariance`, and discarded the uncommitted scratch JSON. (Notably, RFF numbers barely changed after centering fix, confirming RFF's high error on `A_32` is a **subspace capacity limitation** of 512 random ReLUs on 1024-d inputs, not a bug.)
3. **Validation-only `λ_rel` boundary extension (pre-declared and committed before freeze; Test untouched):** all 30 `(method, target)` combinations selected the minimum `λ_rel = 0.01` of the original `{0.01, 0.1, 1, 10}` grid on Validation. Before freezing and with Test still sealed, we declared a strict-superset grid `{1e-4, 1e-3, 0.01, 0.1, 1, 10}` in the protocol and committed it (`5bfe9e3`) before the final `fit-select`. With extended candidates, linear `λ_rel` selections moved to interior values (`0.0001`–`0.01`), confirming the earlier boundary hit.
4. **Dataset velocity mask bug (caught by our own `validate_dataset.py` before `fit-select`):** first packaging computed `vx, vy` on all adjacent frames and left non-zero values on `vel_valid=False` (serve-pause) rows. Validator's `velocity_zero_when_invalid` check failed (`exit 1`); fixed both packager and collector to zero `vx, vy` outside `vel_valid`, patched `labels.npz`, updated its SHA-256 in `manifest.json`, and re-ran **all 20 validator checks to PASS** before any model fitting.
5. **Slow `zipfile.write` on WSL `drvfs` mount:** default 16 KB chunk writes crawled at ~2 MB/s when writing the 4 GB `data.npz` on the host-mounted `C:` filesystem. Replaced with 32 MB chunked `ZipFile.open(...)` streaming (`data.npz` written in **91 s**), without changing dataset contents.

---

## Negative & Null Results

- **Primary negative result (H1 Falsified):** The existing GAR-1 Sensory Lens's single-frame output `f_tilde` (`B_f`) **does not** preserve current position information comparably to raw downsampled pixels at the same dimensionality, nor non-inferiorly to a 4× larger raw-pixel baseline. It loses severe horizontal ball precision and substantial paddle position precision on unseen episodes.
- **Adding random nonlinearity to the readout does not rescue `B_f`:** `rff_512` still fails size-matched non-inferiority (`ball_x` MAE `7.60` vs `2.77` px on `A_16`).
- **Random-ReLU nonlinear probes did NOT beat linear probes on position targets for any method:** e.g., `A_16` mean position MAE `2.02` (linear) vs `2.77` (`rff_512`) vs `7.02` (`rff_128`), and `A_32` `1.38` (linear) vs `5.42` (`rff_512`). Fine position information in raw pixels is largely linearly accessible, whereas fixed single-layer random ReLUs (with our pre-registered biases `b_r ~ N(0,1)` and `H ≤ 512`) were a *worse* readout family than direct linear weights. This is a limitation of the nonlinear yardstick family tested (not proof that no nonlinear readout exists), reported honestly rather than replaced after the fact.
- **`separation_y` (`|ball_y − our_paddle_y|`) is poorly decoded by every method tested:** linear MAE ranges `5.69`–`6.19` px across all representations (vs `ball_y` MAE `0.96`–`2.18` and paddle MAE `1.45`–`5.79` px). Even predicting `ball_y` and `paddle_y` well separately does not make their absolute difference easily decodable with a single linear map (an absolute-value/difference nonlinearity plus coupled errors). Relative spatial separation is therefore a hard target for linear probes of all tested representations.
- **Higher `A_32` dimension does not uniformly lower linear R²:** `A_32` `ball_x` linear MAE improves to `1.38` vs `A_16`'s `1.95`, but `A_32` R² (`0.851`) is below `A_16` (`0.937`) due to occasional large outlier errors on unseen episodes (visible in scatter plot).

## Limitations

1. **Scope limited to P1.1 on one environment:** Only Pong (`ALE/Pong-v5`) current-state properties were evaluated. Velocity (H3), spatial-organization variants (H2), robustness to nuisance transformations (H5), action-conditioned prediction in common ground-truth space (H4 / P1.5), and downstream MFEC learning (H6 / P1.6) have **not yet been run**.
2. **Linear and fixed-RFF probes measure specific readout accessibility, not all possible decoders:** A much larger trained nonlinear network (if backprop were permitted) or a k-nearest-neighbor regressor might decode position from `B_f` slightly better than linear/512-RFF ridge. However, `B_f` loses to `A_16` on **both** linear and `rff_512` probes at equal parameter counts, and `B_f`'s scatter and `R²` show severe spatial bin aliasing — making it very unlikely that a small readout closes a `6.1 px` `ball_x` gap. A **closed-form k-NN position regressor** (non-backprop, distance-based, matching MFEC's retrieval mechanism) is a worthwhile diagnostic to include alongside probes in Stage 2 if approved.
3. **Nonlinear probe family has a high-dimensional projection bottleneck:** `rff_512` projects `d_in` inputs into `512` random ReLUs. For `A_32` (`d_in = 1024`) this loses subspace information relative to linear weights, explaining why `rff_512` non-inferiority against `A_32` is a weaker comparison than size-matched `A_16`. All primary conclusions rely on `A_16` size-matched comparisons (equal 256 dims and equal 257 linear head params / 513 RFF head params per target), which are not confounded by this.
4. **Lens warm-up distribution dependence:** `B_f` filters were fitted on 2,000 Train transitions (~46% random, ~54% tracker policy). Phase C's lens fitted on 2,000 pure random steps may distribute filter energy differently. We did not run a multi-lens-provenance sweep here (P1.1 specifies the existing implementation faithfully fitted on training observations only); testing sensitivity to lens warm-up policy is a clean follow-up check to include in Stage 2 if desired.
5. **Ground-truth label noise is tiny relative to effect sizes, but not zero:** Paddles use exact sprite centroids on unclipped frames and RAM affine (`±0.5` native px = `±0.15` 64-px on average worst case) on wall-clipped frames; ball labels use RAM affine (`0.06` native px median validation residual vs pixel centroids). These residual label errors are **>10× smaller than the `τ_pos = 2.0` px margin** and cannot explain `6` px errors in `B_f`.
6. **Observations pass through the production 64×64 resize and 2-frame luminance max-pool wrapper:** Conclusions apply to the exact GAR pixel stream as implemented in `environments/`, not full-resolution native 210×160 RGB frames.

---

## Reproducibility and artifact locations

### Git-tracked artifacts (committed)
- `docs/research/P1_PERCEPTION_AUDIT.md`, `P1_PERCEPTION_ARCHITECTURE.md`, `P1_EXPERIMENT_PROTOCOL.md`
- `docs/research/P1_1_FROZEN_CONFIG.json` (frozen SHA-256 `cf0a9e961194c8a30ca8d788af1e84a419c9cf5ed1746aab15245425f89a6030`, committed and pushed in `ebcbf4e` before Test access)
- `docs/research/P1_RESULTS.md` (this file)
- `docs/research/figures/p1_1_position_mae.png`, `p1_1_dimension_latency_tradeoff.png`, `p1_1_scatter_parity.png`, `p1_1_ball_present_accuracy.png`
- `docs/research/tables/p1_1_summary.csv`, `p1_1_paired_comparisons.csv`
- Code: `perception/` (`interface.py`, `representations.py`, `probes.py`, `collect_dataset.py`, `package_shards.py`, `validate_dataset.py`), `experiments/p1/run_p1_1.py`, `render_p1_1_tables.py`; tests `tests/test_perception_p1.py`, `tests/test_p1_1_runner_smoke.py`.

### Local raw artifacts in `results/` (git-ignored, retained on disk)
- `results/p1/dataset/`: `data.npz` (4.14 GB), `labels.npz` (14.8 MB), `splits.json`, `episodes.csv`, `manifest.json`, `validation_report.json` (`passed: true`, 20/20 checks), `episode_shards/` (112 per-episode `.npz` shards).
- `results/p1/p1_1_frozen_lens.pt` and `p1_1_frozen_probes.pt` (exact byte-matched by SHA-256 in frozen JSON).
- `results/p1/p1_1_test_results.json`, `p1_1_test_target_metrics.csv`, `p1_1_scatter.npz`, `fit_select.log`, `evaluate_test.log`.

### Exact commands (run from repo root)
```bash
# 1. Unit, firewall, no-leakage, and runner-freeze-gate tests
.venv/bin/python -m pytest tests -q

# 2. Collect dataset (scorer venv; --resume reuses existing 112 shards if present)
.venv-gym/bin/python -u -m perception.collect_dataset --out-dir results/p1/dataset --resume
# (If repackaging shards only, with 32MB fast writer and exact pixel paddle centroids:)
.venv-gym/bin/python -u -m perception.package_shards --dataset-dir results/p1/dataset

# 3. Independent dataset validation (must print "overall passed: True" before fit-select)
.venv/bin/python -u -m perception.validate_dataset --dataset-dir results/p1/dataset

# 4. Fit encoders/probes on Train, select lambda on Validation (never reads Test; requires clean git tree)
#    Already run at commit 1a16e36's code (final grid run on commit 5bfe9e3, clean tree).
#    Do NOT re-run fit-select expecting to keep the frozen Test results — it would overwrite frozen files.
#    For fresh reproduction into a clean directory, clone repo at freeze commit ebcbf4e and run:
.venv/bin/python -u -m experiments.p1.run_p1_1 --stage fit-select --device cuda
git add docs/research/P1_1_FROZEN_CONFIG.json && git commit -m "freeze"   # before evaluate-test
.venv/bin/python -u -m experiments.p1.run_p1_1 --stage evaluate-test --device cuda

# 5. Re-render tables from saved JSON (no new fitting or evaluation)
.venv/bin/python -m experiments.p1.render_p1_1_tables
```

**Recorded test count:** `**38 passed, 0 skipped, 0 deselected** (245.89s — includes encoder/leakage/intercept unit tests, real-git freeze-gate tests, environment worker determinism and clean-close tests, and GAR-1 core tests)` (full repo `pytest tests -q`, 0 skips unless noted below).

---

## Conclusion and recommended next step (Stage 1 gate — decision for researcher)

**P1.1 conclusion:** On raw-pixel Pong streams, GAR's existing Sensory Lens (`f_tilde`, 256-d) **fails H1 information preservation** under pre-registered linear and nonlinear probes: it is decisively outperformed at equal dimensionality by simple 16×16 average-pooled grayscale pixels (`A_16`), especially on horizontal ball position (`8.03` vs `1.95` px MAE) and paddle positions (`5.79` vs `3.20` px for our paddle). This is strong, reproducible evidence that the current perception stage is a real bottleneck for GAR's goal — and gives us a clean, trustworthy offline yardstick (20/20 dataset checks, leak-proof episode splits, verified RAM-vs-pixel labels, git-enforced test freeze) for testing improvements.

**Recommended Stage 2 options (choose explicitly — I will not start Stage 2 without your word):**

- **Option A — Proceed to P1.2 (spatial organization), with one pre-declared protocol clarification I strongly recommend.** In the original P1.2 design, Method C starts from `B_f` (`f_tilde`), which is **already pooled down to a `4×4` grid per filter**. Simply pooling or re-binning a `4×4` map further **cannot recover sub-cell position information already averaged away** (coarse-to-coarser cannot add spatial detail — this is also why `B_f` loses horizontal resolution). I propose P1.2 keep the same `F` filter bank, `A_16`/`A_32`/`B_f` baselines, dataset, and probes, and test spatial organization at **multiple pooling resolutions taken directly from the unpooled `15×15` filter response maps `resp` before the `4×4` bottleneck** (e.g., `C_4x4` = exact `B_f` baseline reference, `C_5x5` ≈ 400-d, `C_8x8` ≈ 1,024-d per-filter adaptive grids, and a stride-8/patch-grid variant), plus a `C_spatial_rebin` control on `B_f` to test whether spatial grouping of `f_tilde` alone helps. All tolerance (`τ_pos = 2.0` px), split files, and probe rules stay frozen from P1.1; we would pre-commit the exact C-variant list and dims before any Stage 2 run and evaluate on the **same held-out 36 Test episodes only after Test settings are frozen** (note: because P1.1 already evaluated on these 36 episodes, treating them as an unchanged benchmark for Stage 2 is standard within P1 — P1.2 selection still happens on Validation only — but I will disclose transparently in `P1_RESULTS.md` that the 36 test episodes are shared across Stage 1 and Stage 2).
- **Option B — Pause P1 offline extensions briefly and run a small k-NN readout check or inspect what `F` filters actually look like** (visualize the 16 frozen `8×8` filters and their response maps on real frames — takes minutes, gives direct visual evidence of why horizontal ball position is smeared before committing to Stage 2 grid sizes). This can be folded into Option A as Step 0.
- **Option C — Different priority from P1.2.** Tell me which direction you prefer (e.g., straight to online MFEC perception validation with a live dashboard — Stage 4 — though I recommend P1.2 first since we now know *why* position info is weak offline).

## Layman's terms (plain-English summary)

- **The big result from our first real perception test: GAR-1's current "eyes" are genuinely worse at telling where things are than a plain, simple thumbnail of the screen.**
- We compared GAR-1's filter bank (`B_f`, 256 numbers per picture) against two simple baselines that just shrink the black-and-white picture by averaging blocks of pixels: `A_16` (also **256 numbers** — exact same size) and `A_32` (1024 numbers, sharper). Everything was tested on 36 complete games the models had never seen during fitting or setting selection.
- **Size for size (256 numbers vs 256 numbers), the lens misses where things are by more than double the pixels of the simple thumbnail:**
  - Ball left-right position: lens is off by **8.03 pixels** on average, versus **1.95 pixels** for the same-sized thumbnail. A simple straight-line formula can read ball left-right position almost perfectly from the thumbnail (`R² = 0.94`) but barely better than guessing the middle from the lens (`R² = 0.46`).
  - Our paddle's height: lens is off by **5.79 pixels**, versus **3.20 pixels** for the thumbnail.
  - Ball up-down position is the one bright spot: the lens gets it fairly close (**2.18 pixels** vs **1.22**), within our pre-set 2-pixel tolerance.
  - The lens isn't just less informative — it also takes about **2.8 times longer** to compute each frame.
- **Even a fancier non-linear reading formula couldn't rescue the lens.** When we tried a non-linear formula to pull ball position out of the lens's numbers, the lens still lost badly to the thumbnail. That means the information really is **missing from the lens's numbers**, not just hidden in a tricky format.
- **Why does this happen?** After computing filter responses, the lens squashes everything into a tiny **4×4 grid of big squares** per filter — each square covers roughly a third of the screen's width. A tiny ball's exact horizontal spot gets averaged into one big blurry bucket. (This is our best explanation and the exact thing we would test next; it is labeled as a hypothesis until tested.)
- **One useful connection to our MFEC finding earlier:** MFEC plays Pong reasonably well using a *larger, motion-aware* version of the lens's key (`B_k`, which includes frame-to-frame change and normalizes the vector), and MFEC doesn't need exact pixel coordinates — it just needs to find "situations that look like ones where going up worked before." So blurry position can still work for nearest-neighbor memory while being terrible for predicting exact next positions. We will test those two uses side by side when we get to downstream MFEC tests.
- **All our rules held up:** the test games stayed sealed until I uploaded and committed the frozen settings on GitHub (`ebcbf4e`), we never touched GAR-1's own code, and all automated checks (ground-truth cross-checks against actual pixels, leak checks, git-freeze guards) passed. Every bug I found along the way is listed openly in Section 7.
- **Where we are stopped:** paused at the Stage 1 review gate, just as planned. My recommendation for the next step is **Option A**: run Experiment P1.2 to test finer spatial grids taken *before* the lens squashes responses down to `4×4` (because squeezing a `4×4` map even smaller can never add lost detail back). Or choose Option B (quick filter visualization first) or Option C (a different priority). Say which option you want and I'll run it.

---

## Part II — Experiment P1.2: Spatial Organization and Pooling (Stage 2)

**Completed and evaluated on held-out Test under a pushed GitHub freeze.** GAR-1 (`gar/core/`), `configs/`, `environments/`, and `baselines/` remain untouched. All C features are single-frame functions of raw pixels and the exact same frozen filter bank as P1.1 (`lens_sha256 = effe24b297445f31f2b87ff937e3645c5c67c646e4a0ef8a4e38dd7f8de8cf2c`, asserted equal to P1.1).

### 1. Headline results — pre-registered H2 is `Null`, with two sharp secondary findings

1. **Pre-registered H2 verdict: `Null`** (`C_4x4_disjoint` per-probe labels: `linear` = `Not supported`, `rff_512` = `Not supported`, computed verbatim by `compute_h2_verdict` from the pre-declared protocol addendum).
   - At matched 256-dimension size on the exact same filters, replacing GAR's overlapping 4×4 adaptive pool with non-overlapping 4×4 bins (`C_4x4_disjoint`) does **not** recover horizontal ball position — linear `ball_x` MAE actually increases slightly from `8.03` to `8.72` px (paired diff `+0.69` px `[+0.63, +0.75]`), `ball_y` is unchanged (`2.17` vs `2.18`, diff `−0.015` px), and paddle MAE improves by only `0.22` px. Mean of the 3 primary position MAEs changes by `+0.14` px (`[+0.10, +0.18]` — slightly worse) on linear and `+0.48` px (`[+0.45, +0.51]`) on RFF-512.
   - **Conclusion on H2 as pre-registered:** GAR's specific overlapping 4×4 bin partition is **not** what destroys horizontal position — simply re-cutting the same `4×4` summary into non-overlapping rectangles does not help.
2. **Secondary finding A (spatial resolution, not overlap, drives linear decodability):** using **finer** spatial bins `C_8x8` (`8×8` bins per filter, 1024-d) instead of `4×4` dramatically improves **linear** position decoding on the same filters:
   - Linear `ball_x` MAE drops from `8.03` → `3.70` px (paired `C_8x8 − B_f` diff **`−4.33` px**, 95% CI `[−4.43, −4.22]`; `R²` rises `0.46` → `0.85`).
   - Linear `our_paddle_y` MAE drops from `5.80` → `1.58` px (paired diff **`−4.23` px** `[−4.77, −3.79]`), and `cpu_paddle_y` from `3.95` → `1.39` px. At 1024-d, `C_8x8` linear localization of paddles **beats raw 32×32 pixel averages `A_32`** (`1.58` vs `1.74` px on our paddle; paired diff `−0.165` px `[−0.18, −0.15]`).
   - Still, at matched 1024-d, `A_32` raw pixels remain better overall on linear `ball_x` (`1.38` vs `3.70` px; paired diff `+2.31` px `[+2.05, +2.52]`), so finer filter bins do not fully match raw pixels on horizontal ball position for a global linear reader.
   - Excessive coarse pooling `C_2x2` (64-d) degrades linear position estimation severely (`ball_x` `11.62` px vs `8.03` on `B_f`), confirming a clean monotonic spatial-resolution effect.
3. **Secondary finding B (pre-declared secondary probe `knn_cos` — non-backprop cosine k-NN): position in filter space is locally clustered nonlinearly, not absent.** This is the most important conceptual result of P1.2:
   - A nearest-neighbor readout on the **exact same `B_f` vectors** that linear probes could barely read (`ball_x` `8.03` px linear) recovers `ball_x` to **`1.335` px MAE** (`R² = 0.926`) and `ball_y` to **`0.395` px** — **beating raw `A_16` linear probe on `ball_x` (`1.95` px)**!
   - On finer bins **`C_8x8` (1024-d), cosine k-NN (`k=10`) achieves sub-pixel ball localization on held-out Test**: **`ball_x` MAE = `0.422` px** (95% CI `[0.35, 0.48]`, `R² = 0.974`) and **`ball_y` MAE = `0.147` px** (95% CI `[0.12, 0.17]`, `R² = 0.999`).
   - By contrast, cosine k-NN on raw pixels is poor at `ball_x` (`5.92` px on `A_16`, `7.40` px on `A_32`). So GAR's filter responses transform the image into a metric space where **ball horizontal position is sharply organized for neighborhood lookup, even though global linear maps cannot read it**.
   - Complementary profile: k-NN is poor at `our_paddle_y` on `B_f` (`4.63` px vs linear `C_8x8` `1.58` px; on `C_8x8` kNN `our_paddle_y` is `2.44` px). Ball position and paddle position are best read by different geometries on these representations.

![P1.2 position MAE](figures/p1_2_position_mae.png)

![P1.2 paired differences vs B_f](figures/p1_2_paired_vs_bf.png)

### 2. Provenance, freeze gates, splits, and verification

- **Dataset:** identical 112 Pong episodes (`168,348` transitions) collected for P1.1 (`60` Train / `16` Validation / `36` Test whole episodes on disjoint seed blocks `50,000+` / `60,000+` / `70,000+`). `data.npz` SHA-256 and `labels.npz` SHA-256 re-verified against `manifest.json` at both `fit-select` and `evaluate-test`; dataset integrity report `passed == True` (20/20 checks).
- **Filters identical to P1.1:** frozen lens fitted on first `2,000` Train transitions only; `lens_sha256` asserted equal to P1.1 (`effe24b2…`).
- **C normalization fitted on Train only:** per-element `mu_c, sigma_c` computed by streaming float64 sums over all Train observations and frozen in `results/p1/p1_2_c_norm_stats.pt`; `z = clamp((x − mu_c) / (sigma_c + 1e-4), −5, +5)`.
- **Train/Validation discipline:** probes (`linear`, `rff_512`, `rff_128`) fitted on Train only with `lambda_rel` chosen on Validation from `{1e-4, 1e-3, 0.01, 0.1, 1, 10}` (`alpha = lambda_rel · N_train`); k-NN `k` chosen on Validation from `{10, 50, 200}` (every method selected `k = 10`).
- **Frozen config & GitHub push gates:**
  - Pre-declared protocol addendum and code committed in `9287b80` (before running `fit-select`).
  - `fit-select` ran on clean HEAD `9287b80` (`447.6 s`, Train/Validation only) and wrote `docs/research/P1_2_FROZEN_CONFIG.json` (SHA-256 `04d67c2e…`, unchanged since freeze).
  - Frozen config committed in `b480ddd` and **pushed to GitHub `origin main`**; `evaluate-test` verified clean working tree, frozen config byte-identical to `HEAD`, all 4 frozen tensor artifact SHA-256s, and `local HEAD == git ls-remote origin refs/heads/main` before loading Test.
  - Validation-selected best C variant (for later H3 reference): **`C_8x8`** (mean validation primary MAE `3.47` px vs `C_4x4_disjoint` `5.59` and `C_2x2` `6.42`). (P1.3 will separately apply its pre-registered rank-based base-representation rule on Validation.)
- **Reproducibility checks passed:**
  - P1.1 baselines `A_16, A_32, B_f` re-evaluated in this run match P1.1's saved test MAEs with **maximum absolute difference `0.0`** across all 30 checked target/probe cells.
  - Full pytest suite after P1.2 implementation: **44 passed, 0 skipped, 0 deselected (`254.58 s`)** (GAR-1, firewall, no-backprop, worker, P1.1, and P1.2 tests). New P1.2 unit/integration tests: 6 tests covering exact bin slices, hand-checked bin averages, shapes, clipping bounds, determinism, serialization round-trip, input validation, k-NN exactness and multi-k consistency, H2 Boolean truth tables, and end-to-end temp-repo freeze gates (including unpushed-freeze refusal with a real local bare `origin` remote).

### 3. Methods compared in P1.2

All C variants use the exact unpooled response maps `resp = einsum("fd,bnd->bfn", F, p_hat).view(B, 16, 15, 15)` from `gar/core/lens.py` and average non-overlapping rectangles given by edges `round(linspace(0, 15, k+1))`:

| Method | Role | Spatial layout per filter | State dim | Standardization |
|---|---|---|---:|---|
| `A_16` | Raw-pixel reference (same dim as `B_f`) | 16×16 block means of 64×64 gray | 256 | Probe-internal Train standardizer |
| `A_32` | Raw-pixel reference (1024-d) | 32×32 block means of 64×64 gray | 1024 | Probe-internal Train standardizer |
| `B_f` | Stock GAR Sensory Lens output | `adaptive_avg_pool2d` to overlapping `4×4` | 256 | Stock lens `mu_f, sigma_f` (2k warm-up), clip ±5 |
| `C_2x2` | Coarse pooling stress test | Disjoint `2×2` bins (edges `0,8,15`) | 64 | Train `mu_c, sigma_c`, clip ±5 |
| `C_4x4_disjoint` | **Primary H2 contrast** vs `B_f` | Disjoint `4×4` bins `[(0,4),(4,8),(8,11),(11,15)]` | 256 | Train `mu_c, sigma_c`, clip ±5 |
| `C_8x8` | Finer spatial bins (matched to `A_32` dim) | Disjoint `8×8` bins (edges `0,2,4,6,8,9,11,13,15`) | 1024 | Train `mu_c, sigma_c`, clip ±5 |

Target definitions and masks are imported unchanged from P1.1 (`make_targets`, `target_mask`): `ball_x, ball_y` evaluated on `ball_present == True` frames; `our_paddle_y, cpu_paddle_y` on all frames; `separation_y = |ball_y_64 − our_paddle_y_64|` (vertical ball-to-our-paddle separation) on `ball_present` frames. Note that `separation_y` combines `ball_y` and `our_paddle_y` errors — that is why `B_f` linear has `ball_y` MAE `2.18` but `separation_y` MAE `6.19` (driven by its poor `our_paddle_y` linear decoding at `5.80` px).

### 4. Complete result tables (machine-rendered from logged JSON)

All numbers below are rendered directly from `docs/research/tables/p1_2_test_results.json` by `python -m experiments.p1.render_p1_2_report_tables` — never hand-copied. Raw CSV is at `results/p1/p1_2_test_metrics.csv` and standalone Markdown at `docs/research/tables/P1_2_TABLES.md`.

<!-- BEGIN P1_2_TABLES -->

### Pre-registered H2 verdict (from frozen gates and paired bootstrap)

- **Overall H2 verdict: `Null`** (computed verbatim by `compute_h2_verdict` per protocol addendum).
- Per-primary-probe `C_4x4_disjoint` vs `B_f` (H2a) labels: `linear` = `Not supported`, `rff_512` = `Not supported`.
- Validation-only best C variant (pre-frozen selection for P1.3 reference): `C_8x8`.
- P1.1 baseline reproducibility check: `passed` (max absolute MAE drift vs P1.1: `0.0`).
- Frozen commit evaluated: `78effd9ef29c6fe6725ceb5d6deb16c8eabec860` (origin/main at test time: `78effd9ef29c6fe6725ceb5d6deb16c8eabec860`; frozen config SHA-256 `04d67c2e38763210…`).
- Test evaluation wall time: `220.01 s`.

#### Probe `linear` — Linear ridge (primary)

| Method | Dim | ball_x MAE [95% CI] | ball_y MAE [95% CI] | our_paddle MAE [95% CI] | cpu_paddle MAE [95% CI] | sep_y MAE | sep_y rel.err | Mean 3-pos MAE (macro-ep) [95% CI] | ball_present acc |
|---|---:|---|---|---|---|---|---:|---|---|
| `A_16` | 256 | 1.948 [1.86, 2.02] | 1.218 [1.16, 1.27] | 3.203 [3.04, 3.40] | 1.707 [1.65, 1.77] | 6.166 | 0.714 | 2.118 [2.05, 2.19] | 0.970 |
| `A_32` | 1024 | 1.378 [1.28, 1.47] | 0.960 [0.88, 1.02] | 1.744 [1.68, 1.80] | 1.447 [1.40, 1.50] | 5.686 | 0.659 | 1.283 [1.22, 1.34] | 0.989 |
| `B_f` | 256 | 8.026 [7.61, 8.33] | 2.184 [2.04, 2.29] | 5.795 [5.39, 6.29] | 3.954 [3.83, 4.08] | 6.191 | 0.717 | 5.222 [5.08, 5.36] | 0.873 |
| `C_2x2` | 64 | 11.616 [11.30, 11.84] | 4.174 [4.08, 4.31] | 7.496 [6.68, 8.54] | 6.054 [5.77, 6.41] | 6.908 | 0.800 | 7.980 [7.71, 8.26] | 0.863 |
| `C_4x4_disjoint` | 256 | 8.718 [8.30, 9.02] | 2.167 [2.05, 2.26] | 5.574 [5.22, 6.02] | 3.640 [3.54, 3.75] | 6.255 | 0.725 | 5.364 [5.23, 5.49] | 0.876 |
| `C_8x8` | 1024 | 3.697 [3.34, 3.97] | 1.064 [0.96, 1.15] | 1.579 [1.51, 1.64] | 1.394 [1.34, 1.45] | 5.624 | 0.651 | 1.892 [1.76, 2.03] | 0.952 |

#### Probe `rff_512` — Nonlinear RFF-512 ridge (co-primary)

| Method | Dim | ball_x MAE [95% CI] | ball_y MAE [95% CI] | our_paddle MAE [95% CI] | cpu_paddle MAE [95% CI] | sep_y MAE | sep_y rel.err | Mean 3-pos MAE (macro-ep) [95% CI] | ball_present acc |
|---|---:|---|---|---|---|---|---:|---|---|
| `A_16` | 256 | 2.769 [2.69, 2.83] | 1.567 [1.52, 1.60] | 3.750 [3.57, 3.98] | 2.995 [2.94, 3.07] | 5.634 | 0.653 | 2.716 [2.64, 2.79] | 0.976 |
| `A_32` | 1024 | 6.610 [6.22, 6.92] | 3.447 [3.30, 3.57] | 5.903 [5.65, 6.21] | 5.733 [5.56, 5.95] | 6.515 | 0.755 | 5.166 [5.01, 5.32] | 0.978 |
| `B_f` | 256 | 7.605 [7.30, 7.83] | 2.681 [2.61, 2.74] | 6.324 [5.82, 6.97] | 4.619 [4.47, 4.81] | 5.985 | 0.693 | 5.567 [5.42, 5.71] | 0.954 |
| `C_2x2` | 64 | 7.132 [6.89, 7.31] | 2.933 [2.88, 2.99] | 5.884 [5.39, 6.52] | 4.012 [3.90, 4.16] | 5.122 | 0.593 | 5.423 [5.28, 5.57] | 0.938 |
| `C_4x4_disjoint` | 256 | 8.434 [8.09, 8.68] | 3.042 [2.98, 3.10] | 6.560 [6.03, 7.23] | 4.628 [4.47, 4.83] | 6.079 | 0.704 | 6.045 [5.89, 6.20] | 0.947 |
| `C_8x8` | 1024 | 8.061 [7.58, 8.42] | 3.039 [2.93, 3.13] | 4.068 [3.97, 4.15] | 4.993 [4.88, 5.13] | 6.116 | 0.709 | 4.781 [4.61, 4.96] | 0.972 |

#### Probe `rff_128` — Nonlinear RFF-128 ridge (capacity sensitivity)

| Method | Dim | ball_x MAE [95% CI] | ball_y MAE [95% CI] | our_paddle MAE [95% CI] | cpu_paddle MAE [95% CI] | sep_y MAE | sep_y rel.err | Mean 3-pos MAE (macro-ep) [95% CI] | ball_present acc |
|---|---:|---|---|---|---|---|---:|---|---|
| `A_16` | 256 | 8.221 [7.99, 8.41] | 5.212 [5.10, 5.36] | 7.701 [7.20, 8.31] | 6.947 [6.69, 7.26] | 7.011 | 0.812 | 7.152 [6.98, 7.33] | 0.939 |
| `A_32` | 1024 | 10.413 [10.14, 10.61] | 6.819 [6.66, 7.01] | 9.757 [8.96, 10.75] | 8.760 [8.28, 9.38] | 7.514 | 0.870 | 9.195 [8.91, 9.48] | 0.902 |
| `B_f` | 256 | 9.995 [9.67, 10.22] | 4.630 [4.56, 4.70] | 8.325 [7.42, 9.47] | 7.326 [6.93, 7.84] | 6.751 | 0.782 | 7.840 [7.56, 8.12] | 0.908 |
| `C_2x2` | 64 | 9.782 [9.57, 9.94] | 4.381 [4.30, 4.50] | 8.095 [7.25, 9.18] | 5.839 [5.55, 6.20] | 6.344 | 0.735 | 7.741 [7.45, 8.04] | 0.890 |
| `C_4x4_disjoint` | 256 | 10.383 [10.08, 10.60] | 5.239 [5.15, 5.36] | 8.548 [7.62, 9.72] | 7.354 [6.96, 7.87] | 6.962 | 0.806 | 8.306 [8.01, 8.60] | 0.902 |
| `C_8x8` | 1024 | 11.062 [10.66, 11.35] | 6.455 [6.26, 6.72] | 8.394 [8.06, 8.82] | 8.919 [8.37, 9.63] | 7.157 | 0.829 | 8.689 [8.58, 8.80] | 0.924 |

#### Probe `knn_cos` — Cosine k-NN (secondary non-backprop probe, never overrides H2)

| Method | Dim | ball_x MAE [95% CI] | ball_y MAE [95% CI] | our_paddle MAE [95% CI] | cpu_paddle MAE [95% CI] | sep_y MAE | sep_y rel.err | Mean 3-pos MAE (macro-ep) [95% CI] | ball_present acc |
|---|---:|---|---|---|---|---|---:|---|---|
| `A_16` | 256 | 5.922 [5.55, 6.25] | 0.888 [0.82, 0.95] | 1.480 [1.17, 1.88] | 0.814 [0.64, 1.08] | 1.552 | 0.180 | 2.726 [2.54, 2.92] | 0.893 |
| `A_32` | 1024 | 7.395 [6.77, 7.86] | 0.942 [0.86, 1.02] | 1.412 [1.13, 1.77] | 1.003 [0.77, 1.36] | 1.628 | 0.189 | 3.027 [2.81, 3.24] | 0.886 |
| `B_f` | 256 | 1.335 [1.10, 1.52] | 0.395 [0.32, 0.45] | 4.625 [3.63, 5.93] | 1.053 [0.93, 1.23] | 3.315 | 0.384 | 2.393 [2.09, 2.70] | 0.969 |
| `C_2x2` | 64 | 3.564 [3.17, 3.86] | 1.642 [1.49, 1.77] | 3.192 [2.78, 3.73] | 1.822 [1.71, 1.95] | 2.593 | 0.300 | 2.719 [2.53, 2.92] | 0.957 |
| `C_4x4_disjoint` | 256 | 1.671 [1.40, 1.88] | 0.532 [0.44, 0.60] | 4.009 [3.15, 5.13] | 1.099 [0.99, 1.26] | 2.955 | 0.342 | 2.241 [1.98, 2.51] | 0.965 |
| `C_8x8` | 1024 | 0.422 [0.35, 0.48] | 0.147 [0.12, 0.17] | 2.436 [2.00, 2.99] | 0.598 [0.53, 0.69] | 2.249 | 0.261 | 1.114 [0.96, 1.27] | 0.981 |

#### R² and normalized RMSE (NRMSE = RMSE / train-target-std) on primary targets

| Method | Linear R² (bx / by / paddle) | Linear NRMSE (bx / by / paddle) | RFF-512 R² (bx / by / paddle) | kNN R² (bx / by / paddle) |
|---|---|---|---|---|
| `A_16` | 0.937/0.983/0.934 | 0.251/0.127/0.257 | 0.915/0.969/0.916 | 0.597/0.988/0.941 |
| `A_32` | 0.851/0.987/0.975 | 0.387/0.113/0.156 | 0.424/0.745/0.788 | 0.473/0.986/0.949 |
| `B_f` | 0.460/0.947/0.804 | 0.736/0.226/0.442 | 0.517/0.930/0.763 | 0.926/0.995/0.721 |
| `C_2x2` | 0.131/0.844/0.647 | 0.934/0.390/0.593 | 0.621/0.920/0.788 | 0.853/0.957/0.867 |
| `C_4x4_disjoint` | 0.395/0.952/0.808 | 0.779/0.217/0.437 | 0.438/0.909/0.745 | 0.913/0.992/0.766 |
| `C_8x8` | 0.852/0.986/0.980 | 0.386/0.115/0.142 | 0.481/0.913/0.901 | 0.974/0.999/0.884 |

#### Paired MAE differences (method − reference, 64×64 px; negative = method better; 95% episode-cluster bootstrap CI)

| Probe | Contrast | ball_x Δ [95% CI] | ball_y Δ [95% CI] | our_paddle Δ [95% CI] | Mean-3 Δ [95% CI] |
|---|---|---|---|---|---|
| `linear` | `C_4x4_disjoint` − `B_f` | +0.691 [+0.63, +0.75] | -0.015 [-0.05, +0.02] | -0.223 [-0.31, -0.13] | +0.141 [+0.10, +0.18] |
| `linear` | `C_8x8` − `A_32` | +2.305 [+2.05, +2.52] | +0.103 [+0.07, +0.13] | -0.165 [-0.18, -0.15] | +0.609 [+0.53, +0.69] |
| `linear` | `C_8x8` − `B_f` | -4.328 [-4.43, -4.22] | -1.117 [-1.16, -1.07] | -4.234 [-4.77, -3.79] | -3.330 [-3.49, -3.18] |
| `linear` | `C_2x2` − `B_f` | +3.595 [+3.47, +3.73] | +2.002 [+1.80, +2.25] | +1.720 [+1.27, +2.25] | +2.756 [+2.53, +2.98] |
| `linear` | `C_4x4_disjoint` − `A_16` | +6.753 [+6.43, +7.02] | +0.946 [+0.88, +1.00] | +2.381 [+2.16, +2.64] | +3.246 [+3.16, +3.32] |
| `rff_512` | `C_4x4_disjoint` − `B_f` | +0.827 [+0.77, +0.88] | +0.362 [+0.33, +0.40] | +0.237 [+0.17, +0.31] | +0.477 [+0.45, +0.51] |
| `rff_512` | `C_8x8` − `A_32` | +1.446 [+1.30, +1.57] | -0.407 [-0.48, -0.34] | -1.844 [-2.12, -1.61] | -0.384 [-0.50, -0.27] |
| `rff_512` | `C_8x8` − `B_f` | +0.447 [+0.25, +0.63] | +0.357 [+0.30, +0.41] | -2.280 [-2.89, -1.77] | -0.786 [-1.00, -0.56] |
| `rff_512` | `C_2x2` − `B_f` | -0.470 [-0.56, -0.37] | +0.256 [+0.18, +0.34] | -0.439 [-0.53, -0.35] | -0.145 [-0.21, -0.08] |
| `rff_512` | `C_4x4_disjoint` − `A_16` | +5.652 [+5.39, +5.86] | +1.474 [+1.43, +1.52] | +2.825 [+2.46, +3.26] | +3.329 [+3.24, +3.42] |
| `rff_128` | `C_4x4_disjoint` − `B_f` | +0.388 [+0.33, +0.45] | +0.613 [+0.54, +0.70] | +0.224 [+0.18, +0.28] | +0.466 [+0.41, +0.52] |
| `rff_128` | `C_8x8` − `A_32` | +0.643 [+0.47, +0.79] | -0.357 [-0.50, -0.19] | -1.381 [-1.95, -0.91] | -0.505 [-0.72, -0.30] |
| `rff_128` | `C_8x8` − `B_f` | +1.062 [+0.95, +1.17] | +1.838 [+1.63, +2.09] | +0.043 [-0.66, +0.63] | +0.850 [+0.64, +1.05] |
| `rff_128` | `C_2x2` − `B_f` | -0.205 [-0.35, -0.04] | -0.242 [-0.34, -0.12] | -0.231 [-0.37, -0.09] | -0.099 [-0.20, +0.01] |
| `rff_128` | `C_4x4_disjoint` − `A_16` | +2.158 [+2.03, +2.27] | +0.025 [-0.12, +0.15] | +0.870 [+0.40, +1.44] | +1.154 [+1.00, +1.31] |
| `knn_cos` | `C_4x4_disjoint` − `B_f` | +0.334 [+0.28, +0.38] | +0.136 [+0.12, +0.15] | -0.624 [-0.83, -0.45] | -0.152 [-0.24, -0.07] |
| `knn_cos` | `C_8x8` − `A_32` | -6.949 [-7.38, -6.40] | -0.793 [-0.85, -0.73] | +1.029 [+0.77, +1.32] | -1.913 [-2.13, -1.69] |
| `knn_cos` | `C_8x8` − `B_f` | -0.905 [-1.05, -0.74] | -0.247 [-0.29, -0.20] | -2.218 [-3.00, -1.58] | -1.278 [-1.48, -1.08] |
| `knn_cos` | `C_2x2` − `B_f` | +2.221 [+2.06, +2.36] | +1.245 [+1.16, +1.33] | -1.462 [-2.22, -0.84] | +0.327 [+0.04, +0.60] |
| `knn_cos` | `C_4x4_disjoint` − `A_16` | -4.255 [-4.54, -3.98] | -0.358 [-0.41, -0.31] | +2.554 [+1.97, +3.26] | -0.485 [-0.68, -0.29] |

#### Validation-selected hyperparameters and head parameter counts (Train/Validation only)

| Method | linear λ_rel (bx / by / paddle) | RFF-512 λ_rel (bx / by / paddle) | linear head params (bx/by/paddle) | RFF-512 head params (bx/by/paddle) | kNN k (selected on Val) |
|---|---|---|---|---|---:|
| `A_16` | 0.001/0.01/0.0001 | 0.0001/0.0001/0.0001 | 257/257/257 | 513/513/513 | 10 |
| `A_32` | 0.001/0.001/0.001 | 0.0001/0.0001/0.0001 | 1025/1025/1025 | 513/513/513 | 10 |
| `B_f` | 0.0001/0.001/0.01 | 0.001/0.001/0.01 | 257/257/257 | 513/513/513 | 10 |
| `C_2x2` | 0.0001/0.0001/0.001 | 0.0001/0.0001/0.001 | 65/65/65 | 513/513/513 | 10 |
| `C_4x4_disjoint` | 0.0001/0.0001/0.0001 | 0.001/0.001/0.01 | 257/257/257 | 513/513/513 | 10 |
| `C_8x8` | 0.0001/0.001/0.001 | 0.0001/0.0001/0.0001 | 1025/1025/1025 | 513/513/513 | 10 |

#### Dimensionality, memory per state, and online latency (measured on Train)

| Method | State dim | Bytes/state (float32) | Median ms/frame | p95 ms/frame | Mean throughput (states/s) |
|---|---:|---:|---:|---:|---:|
| `A_16` | 256 | 1,024 | 0.225 | 0.433 | 3856 |
| `A_32` | 1024 | 4,096 | 0.229 | 0.450 | 3752 |
| `B_f` | 256 | 1,024 | 0.681 | 1.248 | 1297 |
| `C_2x2` | 64 | 256 | 0.697 | 1.287 | 1271 |
| `C_4x4_disjoint` | 256 | 1,024 | 0.703 | 1.364 | 1245 |
| `C_8x8` | 1024 | 4,096 | 0.706 | 1.350 | 1233 |


<!-- END P1_2_TABLES -->

### 5. Figures (rendered from saved JSON and Train-only response maps)

![Filter templates and response maps on Train](figures/p1_2_filters_and_response_maps.png)
*Figure 1 — The 16 frozen 8×8 filters and unpooled 15×15 responses on Train frames (computed before any P1.2 fitting, zero Test data). Filters 0 and 2 (and several others) are horizontal-band detectors with strong responses along the top/bottom court walls and weak horizontal-position selectivity — visually explaining why vertical position (`ball_y`) is easier to decode linearly from `B_f` than horizontal position (`ball_x`).*

![Predicted vs true ball x](figures/p1_2_scatter_ballx.png)
*Figure 2 — Predicted vs. true `ball_x` on held-out Test with linear ridge probes. `B_f` collapses into wide horizontal bands; `C_8x8` linear tightens this into a clear diagonal trend (still slightly less crisp than `A_16`).*

![Dimension and latency](figures/p1_2_dimension_latency.png)
*Figure 3 — Mean primary position error by layout/probe and online single-frame `process()` latency (Train frames).*

### 6. Scientific interpretation — connecting P1.1, P1.2, MFEC, and GAR-1's Rule Book vs. Scrapbook

**Established by held-out data:**
1. **In P1.1 we concluded information was missing from `B_f` for linear readout. P1.2 refines — but does not overturn — that conclusion by showing the information IS present in `B_f` in a locally clustered form.** Linear probes (and random-ReLU ridge probes) cannot decode `B_f` `ball_x` better than `7.6–8.0` px, yet cosine k-NN on the **same vectors** achieves `1.34` px (`R² = 0.926`). It was wrong to generalize "not linearly accessible" to "absent for every reader" — and our pre-registered nonlinear k-NN probe (justified by the brief's instruction to test non-linear accessibility) caught this directly.
2. **Why random-ReLU probes (`rff_512`, `rff_128`) missed what k-NN found:** random ReLU features are a fixed, untrained basis — they don't align axes with the curved manifold of ball position, and on 1024-d features they even hurt linear accuracy (`A_32` linear `ball_x` `1.38` → RFF-512 `6.61` px; `C_8x8` linear `3.70` → RFF-512 `8.06` px). k-NN instead exploits **local metric structure**: points that are close in cosine angle in filter space have very similar physical ball positions. Labeled `[INFERENCE]` on the precise geometry, but the empirical contrast is measured directly above.
3. **Filter geometry explains the orientation asymmetry:** the top PCA filters (`Filter 0`, `Filter 2`) capture horizontal edge bands from Pong's bright top/bottom walls (large static variance in patch outer products). A horizontal-band filter is largely translation-invariant along `x`, so it encodes vertical structure/edges strongly and horizontal position weakly. Adding more non-overlapping bins of those filters (`C_4x4_disjoint` vs `B_f`) keeps that bias; adding **more bins (`8×8`)** gives finer spatial sampling of the subset of filters that *do* localize the ball (visible as localized bright spots on the ball in `F[7]`, `F[11]`, `F[15]`).
4. **Different GAR consumers need different readout geometries — this explains the earlier MFEC vs. GAR-1 split:**
   - **GAR-1's Rule Book is a linear predictor (`phi(z) @ W[a]`).** With RFF off by default, it can only exploit **linearly accessible** state information. For a linear transition model, `B_f` is badly deficient (`ball_x` linear MAE `8.03` px), `C_4x4_disjoint` does not fix it (`8.72` px), and `C_8x8` improves it substantially (`3.70` px) while raw `A_16` (256-d) remains better (`1.95` px).
   - **MFEC / Scrapbook read memories by nearest-neighbor / kernel similarity retrieval** — the exact geometry in which ball position *is* sharp (`0.42` px on `C_8x8`, `1.33` px on `B_f`). That explains why MFEC with lens keys (`k_t`) outperformed GAR-1's Rule-Book-driven loop in Phase C even though P1.1's linear probes scored those lens features poorly.
   - **Prediction for Stage 4 (P1.6, to pre-register before running):** if MFEC's advantage comes from retrieving on this locally position-clustered metric geometry, then on `knn_cos` the relative ranking of representations should resemble MFEC downstream returns more closely than linear probe ranking does. That is now a concrete, falsifiable bridge to test at Stage 4 — **not** evidence yet that `C_8x8` improves actual agent rewards (we have not run an agent with `C_8x8`).

### 7. Engineering findings, transparency notes, and bugs found during Stage 2

1. **Pre-freeze issues caught and fixed by tests before any real P1.2 run (`9287b80`):**
   - Partition function mismatch: initial implementation used `np.array_split(np.arange(15), 4)` (sizes `[4,4,4,3]`, slice `[8:12]`) instead of the protocol's exact pre-registered `[(0,4),(4,8),(8,11),(11,15)]` (sizes `[4,4,3,4]`). Caught by unit test; fixed to exact `round(linspace(0,15,k+1))` boundaries and updated the protocol addendum wording to state the exact formula.
   - Fixture misuse caught early: unit test initially passed 4D RGB arrays into `fit_on_transition_grays` (expects 2D grayscale uint8); fixed fixture to convert via `rgb_to_gray` + `gray_to_uint8` like the runner.
   - `SpatialSensoryEncoder.process()` shape fix (unsqueeze single image to batch of 1) and CUDA memory-stat guard for CPU test runs.
2. **Post-test JSON serialization omission (documented transparently — zero numbers changed):**
   - First `evaluate-test` run (at pushed commit `b480ddd`, `223.0 s` compute) computed `paired_results` correctly and used it to compute the H2 verdict (`Null`), but omitted `results["paired_comparisons"] = paired_results` when writing the JSON output. Plot/table scripts failed fast with `KeyError: 'paired_comparisons'`.
   - Preserved run-1 output untouched in `results/p1/p1_2_test_results_run1.json` (and byte-identical backup `..._run1_missing_paired_key.json`). Added only that one dictionary assignment line in commit `78effd9` and pushed it to `origin/main` (required by `evaluate-test` gates; the first re-attempt was itself correctly blocked by the clean-tree gate because run-1's untracked JSON sat in `docs/`).
   - Re-ran `evaluate-test` once at clean pushed `78effd9` (`220.0 s` compute) and verified programmatically: **maximum absolute difference across every method metric between run 1 and run 2 is exactly `0.0`**, identical H2 verdict (`Null`), and identical `0.0` baseline drift vs. P1.1. Frozen `P1_2_FROZEN_CONFIG.json` was never modified.

## Negative & Null Results (P1.2 additions)

- **H2 as pre-registered is `Null` (not supported):** non-overlapping `4×4` bins (`C_4x4_disjoint`) do not beat stock `B_f` at matched 256-d — they are slightly worse on `ball_x` (`+0.69` px linear, `+0.83` px RFF-512) and slightly better on `our_paddle_y` by only `0.22` px. Switching from overlapping to disjoint bins at `4×4` resolution should **not** be adopted as an improvement to GAR's lens.
- **`C_8x8` does not beat raw pixels overall at matched 1024-d under a linear probe:** `A_32` mean primary MAE `1.28` vs `C_8x8` `1.89` px, and `A_32` still leads on linear `ball_x` (`1.38` vs `3.70` px). Finer sensory bins help a lot relative to `B_f`, but raw downsampled pixels remain stronger for global linear `ball_x` readout.
- **`C_8x8` k-NN advantage is specific to ball coordinates, not universal:** k-NN on `C_8x8` predicts `our_paddle_y` worse (`2.44` px) than linear ridge on `C_8x8` (`1.58` px) and worse than raw-pixel k-NN on `our_paddle_y` (`1.48` px on `A_16`). One representation is not uniformly best under every readout.
- **Random-ReLU ridge probes are a weak nonlinear evaluator on these feature spaces:** `rff_512` and especially `rff_128` performed far worse than both linear ridge and k-NN on high-dimensional features — a methodological lesson for P1.3–P1.5: report nonlinear readout carefully and avoid interpreting random-ReLU failure as proof of missing information.

## Limitations (P1.2)

- **Same 36 Test episodes reused as benchmark:** P1.1 already published baseline test scores on these 36 episodes. For P1.2, no C variant was ever run or selected using Test (all fitting/selection on Train/Validation and freeze pushed to GitHub before Test access), but the benchmark episodes themselves are shared across stages — if Test is repeatedly reused to guide *future* hypotheses, eventual P1.6 online evaluation on fresh environment seeds provides independent confirmation.
- **Single k-NN hyperparameter choice:** `k` was selected on Validation (selected `k = 10` for every method); distance weighting was uniform among the `k` neighbors (MFEC uses Gaussian kernel weights). Kernel-weighted k-NN on keys may differ slightly and belongs in a pre-declared variant, not retrofitted post-test here.
- **Static visual labels only:** P1.2 tested single-frame position estimation (`ball_x`, `ball_y`, paddles) and ball-presence; velocity and dynamics prediction require temporal context (P1.3) and action-conditioned common-target prediction (P1.5). A representation with excellent static k-NN position retrieval (like `C_8x8`) is not automatically optimal for transition prediction — P1.5 tests that directly.
- **Filter bank itself remains the stock PCA / generalized-eigen bank:** P1.2 held `F` fixed (as pre-registered) and only changed spatial aggregation. Whether different filter families (e.g., more motion-selective filters, `use_ctrl_filters`, or higher `n_static` without pooling) fix the linear `ball_x` deficit is a separate question not answered by P1.2.

## Reproducibility commands (P1.2 — exact commands run)

```bash
# Unit & integration tests for P1.2
.venv/bin/python -m pytest tests/test_perception_p1_2.py -q

# Train-only filter & response-map visualization (reads Train rows only)
.venv/bin/python -m experiments.p1.make_p1_2_filter_viz

# Stage 1 of P1.2: fit on Train, select hyperparameters on Validation (NEVER reads Test).
# Requires clean git tree (commit code & protocol first). To reproduce without overwriting frozen
# artifacts in-place, run inside a fresh clone checked out at commit 9287b80.
.venv/bin/python -u -m experiments.p1.run_p1_2 --stage fit-select --device cuda

# Freeze gate: commit and push P1_2_FROZEN_CONFIG.json to GitHub origin main BEFORE evaluate-test.
# (Frozen config used for these results: commit b480ddd; evaluated at pushed serialization commit 78effd9.)
git add docs/research/P1_2_FROZEN_CONFIG.json
git commit -m "P1.2 freeze"
git push origin main

# Single held-out Test evaluation (checks clean tree, origin/main sync, all SHA-256s, baseline drift == 0)
.venv/bin/python -u -m experiments.p1.run_p1_2 --stage evaluate-test --device cuda

# Re-render programmatic tables (also refreshes embedded block in this file) and all P1.2 figures
.venv/bin/python -m experiments.p1.render_p1_2_report_tables
.venv/bin/python -m experiments.p1.plot_p1_2
```

Artifact locations:
- Frozen config (tracked): `docs/research/P1_2_FROZEN_CONFIG.json` (SHA-256 `04d67c2e38763210…`).
- Programmatic test JSON & CSV (tracked JSON, git-ignored CSV): `docs/research/tables/p1_2_test_results.json`, `results/p1/p1_2_test_metrics.csv`.
- Tables Markdown: `docs/research/tables/P1_2_TABLES.md` (embedded above).
- Frozen tensor weights (git-ignored in `results/p1/`): `p1_2_frozen_lens.pt`, `p1_2_c_norm_stats.pt`, `p1_2_frozen_probes.pt`, `p1_2_frozen_knn.pt`; run-1 preserved outputs `p1_2_test_results_run1*.json`; logs `p1_2_fit_select.log`, `p1_2_evaluate_test.log`, `p1_2_evaluate_test_rerun.log`.

## Recommended next step (Stage 2 review gate — decision for researcher)

We are stopped at the **Stage 2 gate**. Evidence now supports two clear, distinct priorities:

- **Option A (recommended) — Proceed to Experiment P1.3 (Temporal information, H3) on the pre-declared base-representation rule, keeping both reading geometries visible.** Our protocol already pre-registered base selection for H3 from **Validation** only among `{A_16, B_f, best C variant}` — where `best C variant` by the pre-registered combined rank rule on Validation is **`C_8x8`** (we'll compute the exact rank formula on Validation and freeze it in P1.3 config). P1.3 tests whether short observation histories improve velocity, direction, and next-position estimation on held-out trajectories. **Protocol adjustment I recommend pre-declaring in P1.3:** alongside linear and RFF-512 probes, include a fixed nonlinear readout that actually works on these manifolds (e.g., a local/kernel ridge or k-NN velocity probe with Train-fitted closed-form linear readout on difference features — zero backprop) because P1.2 proved random-ReLU features are weak on high-dim sensory maps. Velocity is an inherently temporal target where motion channels matter most.
- **Option B — First run a quick P1.2b check on *filter channels* (static-only vs dynamic eigenfilters) at 1024-d before temporal work.** Why: `C_8x8` still trails `A_32` on linear `ball_x` (`3.70` vs `1.38` px). We could test whether the 8 PCA (static) filters vs 8 generalized-eigen (motion) filters carry different linear position information (purely post-hoc explanatory analysis on Train/Validation first, frozen before Test) — or explicitly defer that to future proposals and proceed straight to P1.3.
- **Option C — Jump ahead to the falsifiable MFEC bridge test (part of P1.6 moved earlier)** comparing MFEC on `B_k` vs `C_8x8`-derived keys with a live Pong dashboard. *(Not recommended before P1.3–P1.5 offline checks unless you specifically want early online gameplay evidence; the brief stages P1.6 last to avoid conflating perception and learning.)*

## Layman's terms (plain-English summary)

- **We finished the second eye exam (testing spatial layouts) and the headline pre-registered rule came out `Null`.** Taking GAR's filters and cutting their answers into non-overlapping 4×4 boxes (`C_4x4_disjoint`, same 256 numbers as stock) did **not** help find the ball better than GAR's original 4×4 layout — if anything, finding the ball's left-right spot got slightly worse. So GAR's overlapping boxes aren't the culprit.
- **What *does* help is looking at a finer grid — but only with the right kind of reader.** Cutting the filter responses into 8×8 boxes instead of 4×4 (`C_8x8`, 1,024 numbers) dropped simple straight-line ball-position error from **8.0 pixels to 3.7 pixels**, and guessed paddle heights **better than raw 32×32 pixel blocks** (`1.58` vs `1.74` pixels). It still didn't quite match plain pixels on left-right ball position for a straight-line reader (`3.70` vs `1.38` pixels for 32×32 raw pixels).
- **The surprise discovery: the position was hidden in the lens all along — just not in a straight-line code.** Earlier I said the lens lost ball position information. That was true *for a straight-line formula*, and I want to correct that more broadly: when we used **"find the 10 most similar past memories and average their answers"** (k-nearest-neighbors, no training or gradients at all — basically how MFEC's memory lookup works):
  - GAR's normal 256-number lens features suddenly told us where the ball's left-right position was to within **1.34 pixels** (better than the plain 256-number pixel thumbnail's straight-line `1.95` pixels!).
  - Our finer 8×8 filter features (`C_8x8`) told us where the ball was to within **0.42 pixels left-right and 0.15 pixels up-down** on brand-new test games — **less than half a pixel of error**, on a 64-pixel-wide screen, while nearest-neighbor lookup on raw pixels is off by **6 to 7 pixels**!
- **What this means for GAR and MFEC — one clean story:**
  - GAR's brain has two ways of thinking. Its **Rule Book** predicts what happens next using a **straight-line formula** — and in straight-line formulas, GAR's stock lens (`B_f`) is terrible at left-right ball position.
  - Its **Scrapbook / MFEC memory** thinks by **looking up similar past situations** — and in that "similar situations" geometry, the lens is **amazingly precise** about the ball! That explains why MFEC worked better with lens features than GAR-1's rule-predictor did, even though our straight-line tests in P1.1 made the lens look blind.
- **Also: a nice picture clue from inspecting the filters.** Many of GAR's 16 learned filters are horizontal bar detectors (they fire along the top and bottom walls of Pong, which are bright and never move). Those filters are great at telling *up-down* position and bad at telling *left-right* position — which matches our numbers (`ball_y` was fine, `ball_x` was terrible).
- **Honesty and verification:** all settings were frozen and **pushed to GitHub before touching test answers**, the test ran once on frozen models (`C` variants had never been tested), GAR-1's code was never touched, and the simple pixel/lens baseline scores matched P1.1 to **0.0 difference**. One bug after the run only affected *which summary fields got written into a JSON file* (we forgot to save the paired-comparison table); I fixed that line, re-ran, and proved every model score was **identical to 0.0 difference** to the first run, and wrote that openly in the report.
- **Next choice for you:** I'm paused at the Stage 2 gate. I recommend **Option A** — go to **P1.3 (does remembering recent frames help estimate speed and direction of motion?)**, using the finer spatial grid (`C_8x8`) vs plain pixels vs stock lens with better non-linear readout probes alongside the straight-line ones. Or **Option B** (check static vs motion filters quickly first) or **Option C** (jump ahead to online MFEC game testing). Just tell me which one.
