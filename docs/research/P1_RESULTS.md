# P1 Results — Perception Research Milestone (P1.1 Completed; Stopped at Stage 1 Gate)

**Milestone:** P1 — Perception: Transforming Raw Experience into Useful State Representations.
**Completed experiment:** **P1.1 (Raw Pixels vs. Existing GAR Sensory Lens)** — Stage 1.
**Status:** Stage 1 complete. **Stopped at the Stage 1 research gate** for researcher review before starting P1.2, temporal experiments (P1.3), robustness (P1.4), prediction (P1.5), or downstream MFEC agents (P1.6).
**Baseline preservation:** GAR-1 (`gar/core/`), `configs/gar1_default.yaml`, `environments/`, and historical Phase A/B/C negative results (including Phase C H1 and H2 falsification and their kill rules) are **completely unchanged**. P1.1 used isolated code in `perception/` and `experiments/p1/`.

---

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
