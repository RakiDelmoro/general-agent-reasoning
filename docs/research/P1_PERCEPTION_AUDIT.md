# P1 Perception Audit — Existing Repository & Sensory System

**Milestone:** P1 — Perception (`P1_PERCEPTION_AUDIT.md`, Gate 1 deliverable).
**Date:** 2026-12-28. **Audit type:** Stage 0 read-only source inspection and isolated ground-truth label checks (no experiment datasets collected, no GAR-1 code modified, no test-seed learning runs).
**Goal preserved:** raw visual stream → compact useful state representation → online, non-backpropagation learning, aiming for sample efficiency. Perception is researched milestone-by-milestone, one piece at a time.

---

## 0. Verification of prompt assumptions against source code

The brief asked to verify rather than assume. Four widely repeated descriptions need correction or precision:

| Prior description | Verified code truth | Source |
|---|---|---|
| "Gray observations, 8×8 patches, frozen PCA/generalized-eigen filters" | **True**, with important nuance: PCA is not run on raw pixels — it is run on **contrast-normalized** 8×8 patch vectors (`p_hat`) pooled across all 225 patch locations (`M_0` is 64×64, not 4096×4096). | `gar/core/lens.py:76-92, 161-199` |
| "4×4 spatial pooling" | **True, but bins overlap and pool over patch grid positions.** `adaptive_avg_pool2d` maps a `15×15` response map to `4×4` via index ranges `[0:4], [3:8], [7:12], [11:15]` (verified numerically on basis matrices). Adjacent bins overlap by **1 patch-grid cell = 4 pixels** of offset and share patches. | `gar/core/lens.py:110-115` + numerical basis check |
| "`z_t` is the feature vector (512 dims)" | **Partially incomplete.** The lens emits **three** distinct tensors: `f_tilde` (256-d, single-frame pooled responses), `z_t` (512-d = `[f_tilde_t, f_tilde_t − f_tilde_{t-1}]`, **already contains 1-step temporal delta**), and `k_t` (L2-unit-normalized `z_t`, 512-d by default). Which one is "the representation" must be stated explicitly in every P1 comparison. | `gar/core/lens.py:125-145`; `gar/core/agent.py:162-167` |
| "Architecture uses no observation history" | **False if `z_t` or traces are used.** `z_t` uses `o_t` and `o_{t-1}`. `FeatureTracker` and `GAR1` also maintain EMA traces `h_fast` (`α=0.5`) and `h_slow` (`α=0.1`) of `f_tilde` history. Only `f_tilde` itself is strictly single-frame. | `gar/core/lens.py:125-127, 289-328` |

**Frozen-config check for GAR-1 baseline:** `configs/gar1_default.yaml` and `configs/gar1_v1_frozen.yaml` both set `use_ctrl_filters: false`, `use_rhythm_traces: false`, `use_cycle_tags: false` in `lens`, and `policy.use_planning: false`, `referee.use_chapter_tags: false` (verified; `gar1_v1_frozen.yaml` differs from default only in referee thresholds — SHA-256 `8353b4c582b042088703ea63fe042bf191e5f134f9182365c55247a3fa897d3d`).

---

## 1. Item-by-item repository audit

### 1.1 Sensory Lens implementation (`gar/core/lens.py`)
- Plain Python class `SensoryLens` (`gar/core/lens.py:45-286`) holding plain `torch.Tensor` attributes `F`, `mu_f`, `sigma_f` on `self.device` (float32). No `nn.Module`, `nn.Parameter`, `requires_grad`, or optimizers. Decorated with `@torch.no_grad()`.
- Constructor computes dimensions:
  - `n_patches_side = (64 − 8)//4 + 1 = 15` → `n_patches = 225`.
  - `n_filters = n_static + n_dyn (+8 if use_ctrl_filters)` = **16** default.
  - `d_f = 16 * n_filters = 256` (from 4×4 pooling per filter).
  - `d_z = 2 * d_f = 512`.
  - `d_k = d_z (+2*d_f if use_rhythm_traces) (+12 if use_cycle_tags)` = **512** default (`d_k = 1024` if rhythm on, `524` if cycle on — reported explicitly so dimension changes are never hidden).

### 1.2–1.3 Image preprocessing, normalization & grayscale conversion (two stages)
**Stage A — Environment wrapper (`environments/common_wrappers.py:24-170`, runs inside `.venv-gym` worker subprocess):**
1. ALE `env.step` with `ALE/Pong-v5`, `frameskip=1`, `repeat_action_probability=0.0`, `render_mode="rgb_array"`. Native frame `obs` has shape **`(210, 160, 3)` uint8** (`H=210, W=160` — height 210, width 160; verified).
2. `resize_rgb` (`common_wrappers.py:31-40`) resizes to `(64, 64, 3)` uint8. **`cv2` is NOT installed in `.venv-gym`** (checked 2026-12-28), so it uses **PIL `Image.BILINEAR`** (`_RESAMPLE`), not `cv2.INTER_AREA`.
3. `FrameSkipWrapper` with `frame_skip = 4` runs 4 raw ALE steps, accumulating native float reward (`reward_sum`) and stopping early on `term or trunc`. For `frame_skip > 1`, it takes **`frames[-2:]`** (only the **last 2 resized RGB frames** of the 4-frame window, i.e. raw frames 3 and 4 of the window), converts each to uint8 luminance via `luminance_u8` (`round(0.299R + 0.587G + 0.114B)`, clip 0–255, `uint8`), computes **elementwise `np.maximum`** of those two luminance maps, and stacks that single 2D luminance map into **all 3 channels** (`rgb64` is `(64, 64, 3)` uint8 with `R == G == B`).
   - **Information-loss consequence:** color is removed entirely before the agent ever sees an observation (green right paddle vs orange left paddle vs white ball vs brown background become pure gray levels); because of 2-frame max-pooling, fast-moving objects can appear at **two positions ("ghosting")** within one `o_t`.

**Stage B — Agent pixel adapter (`gar/core/adapters.py:11-20`):**
- `rgb_to_gray(rgb)` computes `(0.299R + 0.587G + 0.114B) / 255.0` in float32 on `device`, returning `(64, 64)` float32 in `[0, 1]`. Because wrapper channels are equal (`R=G=B=L`), this returns `L/255.0` up to float32 rounding.

### 1.4 Patch extraction & contrast normalization (`gar/core/lens.py:76-88`)
- `gray.unfold(1, 8, 4).unfold(2, 8, 4)` → `(B, 15, 15, 8, 8)` → reshape `(B, 225, 64)`. Patches start at rows/cols `0, 4, ..., 56`, covering every pixel (`56+8 = 64`).
- Per-patch statistics over its 64 values: `mean_p` (float32) and `std_p` with **`unbiased=False`** (population std, `/64` not `/63`).
- `p_hat = (p - mean_p) / (std_p + 0.1)`, output `(B, 225, 64)` float32. Range is bounded by patch variance (`±√63 ≈ ±7.94` theoretical max per element).

### 1.5 Filter fitting, provenance & freeze (`gar/core/lens.py:30-41, 148-248`)
- Filters are **not** pretrained on external data and **not** gradient-trained. They are computed closed-form from **2,000 warm-up transition records** via `freeze_from_grays(gray_records)` called by `GAR1._freeze_and_replay()` once `decision_count` reaches `lens.warmup_steps = 2000` (`gar/core/agent.py:383-388`).
- Accumulators (batched 64 records per chunk, `@torch.no_grad()`):
  - `S_0` (`64×64`) = sum of `p_hat_p outer p_hat_p` over **all 225 patches** of `gray_t` for all records; `count_0 = 2,000 × 225 = 450,000`. `M_0 = S_0 / count_0`.
  - `M_delta`: `dp = p1 − p0` on transitions where `valid = not (terminated or truncated)` (note: code excludes **both** terminated and truncated, slightly stricter than spec's terminated-only rule — `lens.py:168-179`). `M_delta = S_delta / count_delta` over the 225 patches of valid pairs.
  - `F_static` = top 8 eigenvectors of symmetric `M_0` (`torch.linalg.eigh`, columns reversed `flip(1)` for descending order) → `(8, 64)`.
  - `F_dyn` = top 8 generalized eigenvectors of `(M_delta, M_0 + eps·I)` with `eps = max(0.01 * trace(M_0)/64, 1e-8)`. Solved via Cholesky whitening `B = L L^T` → `C = L^{-1} B_sub L^{-T}` (code variable `c = l_inv @ a @ l_inv.T` on `m_delta`), symmetric `eigh`, mapped back via `l_inv.T` and **Euclidean-normalized per row** (`lens.py:30-41`) → `(8, 64)`.
  - Stacked `F = [F_static; F_dyn]` → `(16, 64)`. Sign canonicalized so the largest-`|value|` entry in each row is positive. Cloned contiguous.
  - Normalization statistics `mu_f` and `sigma_f`: computed over **both `gray_t` and `gray_next` of all warm-up records** (`c[0]` and `c[3]` in loop at `lens.py:230-238` → **4,000** `f_vec` vectors for 2,000 records), `sigma_f` uses `unbiased=False` with floor `1e-4` (`clamp_min(1e-4)`).
- **After freeze:** `lens_frozen = True` is set; `lens.f_tilde` raises `RuntimeError` before freeze and never updates `F`, `mu_f`, or `sigma_f` afterward. `GAR1` caches `_cached_lens_hash` / `frozen_lens_hash` and asserts byte hash equality on every `lens_sha256()` query (`agent.py:111-117`). Across all 17 Phase C runs `lens_unchanged_since_freeze` was `True`.

### 1.6 Feature aggregation, pooling, and normalization (`gar/core/lens.py:110-127`)
For one grayscale image `g` `(64, 64)`:
1. `p_hat = patch_contrast_norm(g)` → `(225, 64)`.
2. `resp = einsum("fd,nd->fn", F, p_hat)` → `(16, 225)` → reshape `(16, 15, 15)`.
3. `f_vec = adaptive_avg_pool2d(resp, (4, 4)).flatten()` → `(256,)`.
   - Verified exact pooling bins on the 15×15 patch grid per axis: **`[0:4]` (4 patches, covering pixels `0..19`), `[3:8]` (5 patches, covering pixels `12..35`), `[7:12]` (5 patches, covering pixels `28..51`), `[11:15]` (4 patches, covering pixels `44..63`)**.
   - Spatial meaning: each filter produces a `4×4` grid of numbers corresponding to **4 coarse overlapping spatial regions** across the 64×64 image. On an axis, the four bins pool patch-grid intervals `[0:4]` (4 patches, pixel span `[0, 20)`, width 20), `[3:8]` (5 patches, pixel span `[12, 36)`, width 24), `[7:12]` (5 patches, pixel span `[28, 52)`, width 24), `[11:15]` (4 patches, pixel span `[44, 64)`, width 20). Bin centers are at pixel coordinates **`10, 24, 40, 54`** (spacing 14, 16, 14 px), and every adjacent pair **overlaps by 8 pixels**.
4. Standardize & clip: `f_tilde = clamp((f_vec - mu_f) / (sigma_f + 1e-4), -5.0, +5.0)` (`freeze_clip = 5.0`).
   - Output **`f_tilde`: shape `(256,)`, dtype `float32`, bounded in `[-5, 5]`**, flattened filter-major (`filter 0` bins 0..3 row-major, then filter 1, ...).

### 1.7 Output tensors, dimensions, and data types
| Name | Shape (default config) | dtype | Definition | Bytes (float32) | Temporal? | Spatial layout? |
|---|---|---|---|---|---|---|
| `gray` | `(64, 64)` | float32 | `(0.299R+0.587G+0.114B)/255` of grayscale-stacked `obs` | 16,384 | single frame | 64×64 pixel grid |
| `p_hat` | `(225, 64)` | float32 | per-patch contrast-normalized 8×8 patches | 57,600 | single frame | 15×15 patch grid (flattened row-major) |
| `f_vec` | `(256,)` | float32 | pre-standardization pooled responses | 1,024 | single frame | filter-major 4×4 bins |
| **`f_tilde`** | **`(256,)`** | **float32** | standardized, clipped `f_vec` in `[-5, 5]` | **1,024** | **single frame** | **coarse 4×4 bins per filter** |
| **`z_t`** | **`(512,)`** | **float32** | `concat(f_tilde_t, f_tilde_t − f_tilde_{t-1})` (`0` delta at episode start) | **2,048** | **uses `o_{t-1}`** | first 256 dims same 4×4 bins; next 256 same bins |
| `hf_t`, `hs_t` | `(256,)` each | float32 | EMA traces of `f_tilde`: `0.5·h_fast + 0.5·f`, `0.9·h_slow + 0.1·f` | 1,024 each | EMA of history | same 4×4 bins |
| **`k_t`** | **`(512,)`** (default) | float32 | `k_raw / (||k_raw||₂ + 1e-12)` where `k_raw = z_t` (plus optional trace/cycle blocks if switches on) | **2,048** | inherits `z_t` | unit sphere (direction only, scale erased) |

- `F` has shape `(16, 64)`, `mu_f` `(256,)`, `sigma_f` `(256,)` — all `float32`, fixed-size tensors stored by clone in `lens.state_dict()`.

### 1.8 State representation interfaces
- In `GAR1` (`gar/core/agent.py`), `SensoryLens` + inline variables `self.prev_f_tilde`, `self.h_fast`, `self.h_slow` (`agent.py:83-85, 162-167`) produce `f_t, hf_t, hs_t, z_t, k_t`. `prev_f_tilde` is updated in `observe()` to `f_next` (or `None` on `terminated or truncated` at `agent.py:335`). Rule Book RLS models and LSTD consume **`z_t` (512-d)**; Scrapbook consumes **`k_t` (unit-normalized 512-d)** for lookup and stores `z_next_feat` for Bellman target evaluation.
- `FeatureTracker` (`gar/core/lens.py:289-328`) is an existing standalone class encapsulating the exact same `f_tilde`/`z`/`k`/`h_fast`/`h_slow` logic via `encode(...)`, `encode_next(...)`, `advance(...)`, `reset_traces()`. Baselines (`baselines/mfec.py`) use their own lens/tracker path (`mfec.py` keys) — P1 will audit/reuse `SensoryLens` and `FeatureTracker` directly in an isolated wrapper rather than instantiating `GAR1` (so no Rule Book, Scrapbook, referee, or RNG action side-effects exist).

### 1.9 Environment observation interfaces (`environments/`)
- `environments/worker_protocol.py` runs each game inside its own venv subprocess (`python -m environments.worker_protocol`), communicating via localhost socket length-prefixed pickle with explicit separation:
  - `agent_payload = {"rgb": uint8 (64,64,3), "reward": float, "terminated": bool, "truncated": bool}` — exact keys asserted by `tests/test_firewall.py`.
  - `scorer_payload` contains `raw_frames_advanced`, `episode_return_raw`, and scorer-only `info` scalars.
- `environments/pong_worker.py` builds `gym.make("ALE/Pong-v5", frameskip=1, repeat_action_probability=0.0, render_mode="rgb_array")` with `import ale_py; gym.register_envs(ale_py)`.
  - **Action naming quirk (verified):** `get_action_meanings()` on ALE 0.12.1 `Pong` minimal set returns `['NOOP', 'FIRE', 'RIGHT', 'LEFT', 'RIGHTFIRE', 'LEFTFIRE']` — labels `'UP'`/`'DOWN'` do not exist, so `pong_worker.py` resolves `UP → RIGHT` (minimal index 2) and `DOWN → LEFT` (minimal index 3). Empirically reduced action `2` moves our paddle **UP** and reduced `3` moves it **DOWN** (verified via `RAM[51]` and green paddle pixels). Reduced `action_dim = 4`, `full_indices = [0, 1, 2, 3]` in minimal set.
  - `ActionPermutationWrapper` supports hidden permutation (`aba_switch` swaps indices `(2, 3)` for Pong) strictly in scorer/worker scope; `perm_id` never enters `agent_payload`.
  - Pong spec `max_episode_steps` is `None` — episodes end on game-over (21 points) via `terminated=True`, `truncated=False`. A typical 0–21 game against weak/random play lasts ~3,056 raw frames ≈ **764 decision steps**.

### 1.10 Existing dataset & experience collection mechanisms
- `GAR1` keeps `warm_records` (list of up to 2,000 tuples of uint8 grayscale `64×64` CPU tensors + `a, r, term, trunc`) **only until lens freeze**, then sets `warm_records = None` and runs `gc.collect()`. It is a lens-fit buffer, not a dataset API.
- `run_shared_warmup` replays external warm-up files (formerly `results/shared_warmup/*.npz` — cleared during 2026-12-28 cleanup). Those old files were **single-seed uniform random trajectories only** (narrow distribution, no held-out trajectory splits, no labels) and are unsuitable for P1 offline representation evaluation.
- **Conclusion:** P1 needs its own clean, episode-tagged, multi-policy, train/validation/test-disjoint dataset collection harness and persisted dataset files under `results/perception/` (git-ignored) — no reusable labeled dataset exists in the repo today.

### 1.11 Existing prediction models (`gar/core/model.py`)
- `RuleBook` per-action RLS predicts `concat(z_next, [r])` from `phi(z) = [z, 1]` (`d_phi = 513` by default) with matrix `W` `(A, 513, 513)` and covariance `P` `(A, 513, 513)`. Recursive LSTD predicts scalar state value `V(z)` from `r` and `V(z_next)`.
- Both predict **the representation's own latent space (`z_next`) and reward** — not common ground-truth physical quantities. P1.5 requires predicting **common physical ground-truth targets** (`next ball/paddle positions, velocities, events, reward`) so cross-encoder errors are directly comparable (latent prediction error in `z` is at best a supplementary within-method diagnostic).

### 1.12 Configuration & experiment conventions
- Strict YAML loader `gar/core/config.py` (`load_config(path, overrides=...)`) rejects unknown keys against `DEFAULTS` schema and fills defaults; partial overrides merge deep over defaults.
- GAR-1 config defaults (`lens` block): `image_size: 64, patch_size: 8, stride: 4, n_static: 8, n_dyn: 8, warmup_steps: 2000, freeze_clip: 5.0, use_ctrl_filters: false, use_rhythm_traces: false, use_cycle_tags: false, cycle_tag_scale: 0.1`.
- Conventions: pre-declared protocols committed before test evaluation; seeds separated by role; full-word module/directory names (D-017); reports with `## Negative & Null Results` and `## Limitations`; PyTorch tensors / NumPy arrays with SHA-256 provenance.

### 1.13 Existing tests & experiment reports
- Core invariant tests on current codebase: `test_no_backprop.py` (monkeypatches `.backward` to raise, runs 2,000 warm-up + 2,500 learning steps, checks finite tensors & fixed `data_ptr`), `test_rls_exact.py`, `test_lstd_small_mdp.py`, `test_memory_integrity.py`, `test_referee_fsm.py`, `test_eval_purity.py`, `test_firewall.py` (scans `gar/core/*.py` for game/RAM terms and asserts `act`/`observe` signatures and `agent_payload` exact keys), `test_env_workers.py`, and `test_baselines_and_config.py` (strict config checks, lens switch dims, MFEC/GAR-1 lens-hash parity, snapshot round-trips).
- At 2026-12-28 cleanup (D-022/D-023), closed-phase calibration/diagnosis/dashboard tests and the old GAR-1 matrix-runner tests (`run_train`/`run_matrix` harness) were removed from HEAD along with `experiments/`; all remain in git commit `ca8a8f3`.
- Prior closed-phase reports and tables live in git archive commit `ca8a8f3` (`docs/experiments/phase-a/`, `phase-b/`, `phase-c/` at that commit). They were removed from the active working tree on 2026-12-28 (D-023) to keep the repository clean for starting GAR research from Perception.

### 1.14 Existing baseline & stopping-rule constraints
- **GAR-1 baseline is fixed:** H1 (stationary Pong performance vs null/Rule Book) was **falsified** on test seeds `[0,1,2]` (`GAR1_frozen` `-21.00` at 100k/250k; `MFEC` `-18.07` on identical frozen lens keys). H2 (Surprise ON vs OFF on A→B→A) was **not supported** on seeds `[0,1]` (archived full report: `git show ca8a8f3:docs/experiments/phase-c/phase_c_pong_results.md`).
- Pre-registered **kill rules remain in effect for GAR-1**: no declaring GAR-1 successful, no editing GAR-1 equations/defaults, no launching Maze/Mario or optional-module sweeps as GAR-1 benchmark claims.
- **How P1 fits without violating kill rules:** P1 evaluates **perception in isolation** via read-only offline probes (position, velocity, robustness, next-state physical prediction) on held-out episodes — it does not reverse or bypass GAR-1's H1/H2 verdicts. Only Stage 4 (P1.6 downstream utility) involves learning a policy/value function, and our protocol designs P1.6 to compare representations under an **identical fixed non-GAR-1 learner** (e.g., fixed MFEC episodic value memory on each representation's lookup keys) so it never alters GAR-1 and never claims GAR-1 beat its null baseline.

---

## 2. Exact end-to-end transformation (current GAR-1 image → features)

```
ALE raw obs (210,160,3) uint8
  └─ PIL Image.BILINEAR resize → (64,64,3) uint8 per raw frame (4 raw frames per decision step)
  └─ uint8 luminance L_j = rint(0.299R+0.587G+0.114B) on frames[-2:] (last 2 of 4 raw frames)
  └─ L_obs = max(L_{t,3}, L_{t,4}) uint8 (64,64), stacked to 3 identical channels → agent obs (64,64,3) uint8
      [information lost: color entirely; temporal averaging/max ghosting of frames 3 & 4; spatial detail > Nyquist of 64×64]
  └─ rgb_to_gray: gray = L_obs / 255.0  → (64,64) float32 in [0,1]
  └─ unfold(8, stride 4): (15,15,8,8) → reshape (225,64)
  └─ per-patch contrast norm: p_hat = (p - mean_64(p)) / (std_64_unbiasedFalse(p) + 0.1)
      [information lost: per-patch DC mean luminance/brightness; contrast scale normalized away relative to std]
  └─ einsum F (16,64) with p_hat → resp (16,15,15)
  └─ adaptive_avg_pool2d(resp, (4,4)) [overlapping 4×4 bins on 15×15] → f_vec (256,)
      [information lost: within-bin variation (~20×20 px receptive support per bin); fine spatial offsets below bin spacing]
  └─ f_tilde = clamp((f_vec - mu_f)/(sigma_f + 1e-4), -5, +5)  → (256,) float32  [single-frame pooled feature]
  └─ z_t = [f_tilde_t, (f_tilde_t - f_tilde_{t-1} or 0)]       → (512,) float32  [adds 1-step temporal difference]
  └─ k_t = z_t / (||z_t||_2 + 1e-12)                           → (512,) float32  [unit sphere: global magnitude lost]
```

---

## 3. What is frozen vs learned/updated, and potential information losses

### Frozen vs learned
- **Frozen after 2,000 warm-up transitions:** `F` (`16×64`), `mu_f` (`256`), `sigma_f` (`256`), patch geometry, pooling geometry, and grayscale conversion.
- **Learned/updated continuously at runtime (outside perception):** Rule Book `W, P, A_lstd, b_lstd, theta_V`; Scrapbook tensors `Q, r_bar, k_next, z_next_feat, p_done, n, ...`; referee EMAs (`noise2`, `ema_lev`) and mode/counters. Perception itself (`f_tilde`) does **not** adapt online after warm-up.
- **Short-term stateful perception variables (reset on episode end):** `prev_f_tilde`, `h_fast`, `h_slow`.

### Potential information losses in the current pipeline (by stage)
1. **Color (`(210,160,3)` → luminance):** hue information is completely lost because `FrameSkipWrapper` stacks one luminance map into 3 identical channels. Specifically, our right paddle (`RGB 92,186,92`) and CPU left paddle (`RGB 213,130,74`) have **nearly identical grayscale luminance** (exact values in §5 below): they differ by only ~1.3 gray levels out of 255, so **spatial location (left vs right) is the primary cue distinguishing our paddle from the opponent's**.
2. **Downsampling to 64×64:** native ball is a `2×4` pixel sprite (`small_white` width 2, height 4 verified in raw `210×160`). At 64×64 each native pixel averages ~`0.4` horizontally and `0.30` vertically — the ball becomes a **~1.5×1.5 px** blurred blob peaking at grayscale ≈ `0.62` against court background `0.34` (verified directly on `FrameSkipWrapper` output). Sub-pixel objects are vulnerable to pooling loss.
3. **Frame-skip max-pooling of last 2 frames:** merges two consecutive ball positions into one luminance-max image → ghosting of a fast ball, and partial smearing of vertical paddle motion.
4. **Per-patch contrast normalization `p_hat`:** subtracts mean patch intensity (DC removal) and divides by `std + 0.1`. Pure brightness/contrast offsets are suppressed (good for H5 invariance, bad if absolute luminance carries meaning). Background-only patches have tiny `std` (~0.01–0.05 from resize blur) → `std + 0.1` keeps them from exploding, but filtered responses still respond to background gradients and scoreboard digits.
5. **Spatial pooling to 4×4 per filter:** each filter collapses 15×15 spatial responses into 4 overlapping bins of 20×20 px support. Fine position differences (e.g., a 1–2 px ball shift, which is ~10% of ball-to-paddle spacing precision) are heavily attenuated by 20-px averaging and `adaptive_avg_pool2d` bin overlap.
6. **Standardization & clipping at ±5:** clips extreme activation tails (saturates high-salience events such as rare ball positions far from mean activation).
7. **Unit-norm key `k_t`:** divides by `||z_t||₂`, erasing overall activation magnitude (e.g., distinguishing a high-contrast bright ball frame from a dim one if all components scale together).

---

## 4. Spatial organization and observation history (direct answers for Gate 1)

- **Does current output have spatial organization?**
  - **`f_tilde` (256-d):** Yes, **coarse spatial grid structure** — 16 filters × `4×4` spatial bins (row-major flattening per filter: `f_tilde.reshape(16, 4, 4)` recovers the exact spatial map per filter). On each axis the four bins have receptive pixel spans `[0, 20)`, `[12, 36)`, `[28, 52)`, `[44, 64)` (widths 20, 24, 24, 20 px, centers at `10, 24, 40, 54`), overlapping adjacent neighbors by **8 pixels**. `adaptive_avg_pool2d(15→4)` bin overlap plus 8×8 patches at stride 4 make outer and inner bins non-uniform in width and cause smooth spatial cross-talk between neighboring bins.
  - **`k_t` (512-d unit norm):** flattening + unit-norm scaling mixes nothing spatially (`reshape(16, 4, 4)` on each 256-half still aligns spatially, since scaling by positive scalar `1/||z||` and concatenation preserves index positions up to scalar factor). Cosine distance in `k_t`, however, compares whole vectors without explicit spatial alignment weighting — shifting an object slightly moves activation mass across neighboring overlapping bins.
- **Does current architecture use observation history?**
  - `f_tilde` alone: **No**.
  - `z_t`: **Yes — exactly 2 frames** (`o_t`, `o_{t-1}`) via difference `Δf`.
  - `h_fast`/`h_slow` in `FeatureTracker` and `GAR1`: **Yes — exponential moving averages** (effective time constants ~2 and ~10 decision steps), though by default `use_rhythm_traces: false` so `h_fast/h_slow` are **computed on every step but never appended to `k_t`** in default GAR-1 — pure dead computation for policy decisions unless switched on (`lens.py:134-135` only uses them if `use_rhythm_traces`).

---

## 5. Evaluation-only ground-truth labels for Pong (verified at Stage 0)

We tested ground-truth availability directly against native RGB sprite positions inside `.venv-gym` (evaluation-only; never touched by any agent/encoder):

| Ground-truth variable | Verified source | Verification result |
|---|---|---|
| **Ball position `(x, y)`** | ALE RAM `RAM[49]` (x register), `RAM[54]` (y register) via `env.unwrapped.ale.getRAM()` | During active play (`RAM[11] == 0`), linear fit to native white ball sprite centroid gave `corr = 1.0000` for both axes, residual MAE **0.022 px** (x) and **0.055 px** (y) over paired frames: `x_native ≈ RAM[49] − 48.5`, `y_native ≈ RAM[54] − 12.5` (e.g. `RAM[49]=116, RAM[54]=140` ↔ white ball sprite pixels at `x=67..68, y=126..129`). |
| **Player (right/green) paddle Y** | ALE RAM `RAM[51]` | Correlation **0.998** with green paddle vertical center (`16 px` tall block at `x=140..143` native). Action `2` (UP) decreases `RAM[51]`; action `3` (DOWN) increases it. |
| **CPU (left/orange) paddle Y** | ALE RAM `RAM[50]` (shadow copy at `RAM[21]`) | Correlation **1.0000** with orange paddle row center (`y_native = RAM[50] − 7.5`, MAE 0.0 px on unclipped rows). |
| **Score** | Cumulative exact ALE scalar rewards (primary, 100% exact) + RAM cross-check | ALE Pong reward is exact `+1.0` / `-1.0` per point. `RAM[13]` was observed incrementing `0→1→2→...` on `-1.0` reward events (CPU/opponent score). Player score register `RAM[14]` remained 0 in losing runs (no `+1` occurred in probe); **Stage 1 dataset validation will assert `RAM[14]` equals cumulative `+1` reward count before using RAM scores, while cumulative scalar reward counts are exact by construction.** |
| **Serve / intermission state** | ALE RAM `RAM[11]` | Counts down `58, 57, ..., 1, 0` (~1 per raw ALE frame) after each point; while `RAM[11] > 0` ball registers `RAM[49]=0, RAM[54]=0`. Serve-pause frames are a **clean, exact binary label** (`in_play = (RAM[11] == 0)`) and define when ball velocity is meaningful. |
| **Ball velocity `vx, vy`** | Finite difference of `RAM[49], RAM[54]` at observation cadence | Brief's formula `vx = (x_t − x_{t-1})/Δt`, `vy = (y_t − y_{t-1})/Δt` in native pixels per decision step (or per raw ALE frame), computed **only** on transitions where serve timer is `0` on both endpoints **and** no point was scored/reset in between (`|Δ| ≤ max_step_px`, pre-declared continuity filter = 40 native px per 4-frame step, verified against observed in-play speed ~4–8 px per 4 raw frames). Velocities derived from position differences are evaluation targets, never simulator-RAM privileged inputs. |
| **Collision & terminal events** | Native reward (`r ≠ 0` scoring events), wall/paddle bounces (`sign(vx)` or `vy` sign flips on non-score in-play transitions), and episode flags (`terminated`, `truncated`) | All events are defined deterministically in the label builder from RAM positions + velocity sign flips + scalar reward/flags; cross-checked on validation samples during dataset validation tests. |
| **Oracle privileged state diagnostic** | Ground-truth vector `[ball_x, ball_y, paddle_y_ours, paddle_y_cpu, vx, vy]` (standardized on train labels) | Used only as a separate diagnostic upper-bound row in probe tables — never concatenated with or fed to any perception encoder. |

### Verification of paddle grayscale brightness collision in 64×64 agent observations

Let's compute exact luminance values of the two paddle colors as they appear in grayscale:
- Green right paddle `(92, 186, 92)` → `0.299*92 + 0.587*186 + 0.114*92 = 27.508 + 109.182 + 10.488 = 147.18` (`/255 = 0.577`).
- Orange left paddle `(213, 130, 74)` → `0.299*213 + 0.587*130 + 0.114*74 = 63.687 + 76.310 + 8.436 = 148.43` (`/255 = 0.582`).
- **The two paddles differ by only `~1.25` gray levels out of 255 (`0.005` in `[0,1]`) after grayscale conversion.** Only their **spatial location** (left vs right of court) separates which paddle is ours. This makes **spatial organization (H2)** and **positional decoding (H1)** directly consequential for Pong: a representation that blurs or pools away left/right identity risks conflating our paddle with the opponent's.

---

## 6. Limitations of current environment & evaluation infrastructure

1. **Visual start / serve pauses:** ~8–15% of random-play frames are serve intermission (`RAM[11] > 0`, ball invisible/zero-position registers). Any dataset that does not mask or separately label `in_play` will have ambiguous ball position targets when the ball is not on screen. **Rule for P1:** record `ball_present = (RAM[11] == 0 and ball_ram_valid)` and evaluate ball-position error primarily on frames where `ball_present == True` (with `in_play` binary classification itself evaluated on **all** frames — predicting whether the ball is in play from pixels is a clean discrete perception task). Do not fabricate ball coordinates for invisible-ball frames as regression targets without masking.
2. **2-frame max-pool ghosting (`frames[-2:]`)** means `o_t` at frame_skip=4 sometimes shows the ball at two adjacent positions. Evaluation labels must align to the **final raw frame** of the skip window (`obs_after_step` and `RAM` read *after* `env.step` returns — exact post-action state `s_{t+1}`) and this temporal offset vs mid-window frames is documented and tested. For H3 velocity labels derived from `(pos_t − pos_{t-1})/Δt` over 4-frame decision intervals, 4-frame displacement remains the true average displacement between post-window states.
3. **Single score distribution under random play:** uniform random action on Pong produces almost exclusively `-21` scorelines (~83% serve pauses, few paddle hits, ball moves almost purely diagonally at uniform speed). A dataset built purely from uniform random policy would severely under-sample paddle collisions, diverse ball `vx` speeds, and high-speed rallies. **Mitigation:** mix uniform random with a scorer-only scripted ball-following policy (plus noisy/mixed variants) to cover diverse paddle positions, rallies, speeds (ball speed increases on paddle hits in Pong), directions, and collisions — documented in `P1_EXPERIMENT_PROTOCOL.md`.
4. **Subprocess worker path vs direct `.venv-gym` collection:** `WorkerClient` enforces the strict `agent_payload` firewall (good for online GAR-1 agents). For **offline perception dataset generation**, running a dedicated collector script under `.venv-gym/bin/python` that uses `environments.pong_worker.make_env` for identical pixel preprocessing and separately writes `data.npz` (observations/actions/rewards/flags only) and `labels.npz` (RAM-derived evaluation labels only) is simpler, faster (no pickle transfer of 50k frames), and keeps labels in a **separate physical file** so encoder code cannot even open them by accident. No changes to `environments/worker_protocol.py` are needed.
5. **No `scipy` / `sklearn` / `cv2` installed** in either venv (`PyTorch 2.11.0+cu128`, `numpy 2.5.5`, `PIL 13.0.0`, `matplotlib 3.11.2` present). Probes, metrics, bootstrap CIs, and dataset transforms will therefore be implemented with **PyTorch and NumPy/PIL only — zero new dependencies needed**. Closed-form ridge solvers (`torch.linalg.solve` / `lstsq`) require **no gradient descent and no backpropagation**.

---

## 7. What can be reused without modification vs what is genuinely missing

### Reusable without modification (zero changes to `gar/core` or `environments/`)
- `gar.core.adapters.rgb_to_gray` (exact outer grayscale adapter).
- `gar.core.lens.SensoryLens` (`freeze_from_grays`, `f_tilde`, `build_z`, `build_key`, `lens_sha256`, `state_dict`/`load_state_dict`) — used for Method B with config matching `gar1_default.yaml` lens block (`n_static=8, n_dyn=8, patch_size=8, stride=4, freeze_clip=5.0`, optional switches off unless ablated).
- `gar.core.lens.FeatureTracker` — reusable reference implementation for 1-step delta / EMA trace checks (though P1 will write its own explicit episode-boundary-safe history wrapper in `perception/` so history length `k` is explicit and batch-encodable offline without hidden state).
- `environments.pong_worker.make_env` and `FrameSkipWrapper` — exact GAR pixel observation pipeline for dataset collection.
- Strict config schema conventions (`gar/core/config.py` defaults pattern), standard seed isolation via `random.seed`, `np.random.default_rng` / `np.random.PCG64`, and `torch.Generator` instances with explicit seeds, and firewall testing patterns (`tests/test_firewall.py`).

### Genuinely missing (to be implemented in isolated `perception/` package at Stage 1+)
1. **Offline batch representation encoders with clean interface** returning structured outputs (`state`, `metadata` with method name/dim/latency, optional `sensory_features`/`spatial_features`/`temporal_features`) and deterministic batched encoding for datasets (no shared mutable trace state across shuffled/split frames — history is passed explicitly per episode slice so frames from different episodes never mix).
2. **Fixed raw-pixel baseline** (`Method A`) — downsampled grayscale without learned filters.
3. **Explicit spatial-grid variants** (`Method C`, Stage 2) — non-overlapping vs finer/coarser grids built from the same frozen `F` responses (`pool_f_vec_from_phat` hardcodes `(4,4)` pooling, so custom pool sizes must be computed in `perception/` via `F` + `patch_contrast_norm` + `adaptive_avg_pool2d` / explicit disjoint slicing — reusing `lens.F`, `mu_f`, `sigma_f` math without modifying `lens.py` — and normalized with matching train statistics).
4. **Configurable observation-history encoder** (`Method D`, Stage 3) — explicit `history` list of `o_{t-k+1} ... o_t`, episode-boundary resets, zero action/reward inputs.
5. **Dataset collector + sidecar label builder + episode-disjoint split manifest** with RAM-vs-pixel verification tests, exact `in_play`/velocity-validity masks, and hash manifests.
6. **Closed-form probe harness** (linear ridge regression and fixed-seed random-feature nonlinear ridge, capacity-controlled by parameter count) with train-only fitting, validation-only model/regularization selection, one-shot test evaluation, and **episode-clustered** bootstrap confidence intervals and paired comparisons.
7. **Nuisance variation generator** (brightness/contrast/tint/gamma shifts verified to preserve ground-truth state and not erase the ball sprite) for P1.4.
8. **Common-target action-conditioned prediction harness** (targets in physical ground-truth coordinates, never cross-encoder latent error).

---

## 8. Summary answers to Gate 1 questions

- **What it actually does:** GAR-1's perception turns 4-frame-skipped, 2-frame luminance-max-pooled, color-stripped 64×64 images into 225 contrast-normalized 8×8 patches, projects them through 8 static-PCA and 8 motion-generalized-eigen filters of patch vectors fitted on 2,000 random warm-up transitions, pools each filter's 15×15 response map into an overlapping 4×4 grid (`f_tilde`, 256-d), and optionally concatenates 1-step feature change (`z_t`, 512-d) and L2-normalizes (`k_t`).
- **Spatial organization:** Coarse 4×4 bins per filter — present, but overlapping with 20×20 px support. Fine positional precision is strongly compressed.
- **History:** `f_tilde` has none; `z_t` already includes 1-step delta (`Δf`); EMA traces exist in code (`FeatureTracker`, `GAR1`) but are excluded from `k_t` and `z_t` by default switches.
- **Why P1 is the right starting milestone:** Our prior diagnosis and Phase C results show MFEC's memory on these exact keys learned Pong values (`-18.07`) while GAR-1's full loop did not (`-21.00`), and that pixel prediction error (`s_fast`) is not cleanly selective for physics swaps. Perception is the upstream foundation shared by every downstream module — measuring **exactly what information it preserves and loses** is the correct first step before touching memory or learning rules.

## Negative & Null Results (from audit findings)

- GAR-1's default `k_t` lookup key is **unit-normalized `z_t` (512-d)** containing `f_tilde` plus `Δf`, not pure 256-d spatial features — yet the codebase also has an existing `FeatureTracker` and multiple ad-hoc ways to compute features. Without explicitly fixing which tensor is evaluated (`f_tilde` vs `z_t` vs `k_t`), "evaluate the Sensory Lens" would be ambiguous.
- Prior warm-up datasets were random-policy-only on single seeds — unsuitable for clean train/val/test trajectory splits and velocity/collision diversity.

## Limitations

- Stage 0 did not train probes or run any P1.1–P1.6 experiments; numbers above for filters/dims come from code inspection and tiny label-verification probes on ALE/Pong-v5 seed 123, not final test-set measurements.
- Player score RAM byte (`RAM[14]`) was not yet observed on a positive score; protocol avoids relying on it by using cumulative scalar reward counts as exact score labels and requires a validation assertion before using any RAM score byte.

## Layman's terms (plain-English summary)

- Before changing any code, I read exactly how GAR-1 turns game pictures into numbers and checked every claim against the real files. GAR-1's core code, game environments, and baselines were left completely untouched. I cleaned out 9.4 GB of old result files and removed old phase reports and GAR-1 matrix runners from the active folder so GAR starts fresh from Perception (everything historical stays recoverable in git commit `ca8a8f3`).
- What we found about GAR-1's "eyes": pictures are shrunk to 64×64 in pure black-and-white (color is thrown away), cut into tiny 8×8 patches whose brightness is normalized away, passed through 16 filters chosen during a 2,000-step warm-up and then frozen forever, and averaged into a 4×4 grid of numbers per filter (256 numbers in `f_tilde`). The vector GAR-1 actually feeds into its models (`z_t`, 512 numbers) also glues on how those 256 numbers changed since the last frame — so `z_t` already includes a small piece of motion information, which we must be careful to separate from single-frame information in our tests.
- Two discoveries matter for the experiments: (1) our paddle and the opponent's paddle end up almost the exact same shade of gray once color is removed, so knowing *where* things are is crucial; and (2) pooling into overlapping 20-pixel-wide patches blurs fine ball position details.
- I also verified exact answer-key labels for testing (ball position, both paddle positions, serve-pause flag, and score) by cross-checking the game's internal memory registers against the actual pixels they draw. Those labels will be stored in a separate file that perception code is never allowed to read, so tests measure real vision rather than memorizing leaked answers.
- Next step (awaiting your go-ahead to leave Stage 0): Stage 1 — collect a clean, diverse set of Pong episodes split by whole episode into training, validation, and test sets, and run Experiment P1.1 comparing simple downsampled pixels against GAR-1's existing Sensory Lens.
