# P1 Perception Architecture Proposal (Milestone P1)

**Status:** Stage 0 proposal (written 2026-12-28 before any P1 implementation). Implementation starts only after Stage 0 gate approval.
**Scope discipline:** Isolated from GAR-1. `gar/core/` and `environments/` are **not** modified. No new generic learning algorithm, memory system, reward shaper, or policy architecture is introduced. No backpropagation or gradient optimizers anywhere (encoders, filters, probes, and predictors are all closed-form or fixed functions).

---

## 1. Design principles

1. **One clean responsibility:** Perception maps observations (plus optional prior observations) to a compact representation `z_t = f(o_t, ..., o_{t-k+1})`. It never receives the current action `a_t`, reward `r_t`, simulator info/RAM, score labels, or episode index as input.
2. **Explicit history, zero hidden cross-episode leakage:**
   - Online interface: `perception.process(observation=..., history=...)` with `history` explicitly passed (sequence of prior `o` tensors/arrays, oldest→newest, length `k-1`), episode-boundary aware.
   - Offline batch interface: `encode_episode(observations [T,64,64,3])` encodes a complete episode's observations with causal history *within that episode only* — never pulling history from a previous episode and never from future frames `o_{t+1}`. This guarantees that shuffling or batching frames during probe training cannot leak future or cross-episode information into a feature.
3. **Strict physical separation of ground truth:**
   - Encoder input objects contain **only** pixel arrays (`uint8 (64,64,3)` or float32 grayscale derived solely from them).
   - Labels live in a **separate file** (`labels.npz`) loaded only by the evaluation harness (`perception/evaluation.py`), never imported or opened by encoder modules.
   - Encoder modules contain zero `ale_py`, `getRAM`, or game-name imports (enforced by extending the `test_firewall.py`-style token scan to `perception/` encoder modules).
4. **Reuse without duplication:** Reuse `gar.core.adapters.rgb_to_gray` and `gar.core.lens.SensoryLens` (`F`, `mu_f`, `sigma_f`, `freeze_from_grays`, `patch_contrast_norm`, `f_tilde`) directly. New pooling geometry (Method C) reuses the frozen `lens.F` and `lens.patch_contrast_norm` and applies explicit spatial pooling in `perception/` — it does not rewrite PCA/eigen logic.
5. **Closed-form, reproducible computation:** All operations run under `torch.no_grad()`. Any trainable parameters (lens filters/normalization from training observations; ridge probe weights; random-feature probe weights) are deterministic functions of `(train_data, seed, hyperparameters)`. Tensor dimensions and dtypes are fixed per method instance.

---

## 2. Package layout (created in Stage 1 — isolated from GAR-1)

```
perception/
  __init__.py
  interface.py            # PerceptionOutput dataclass + PerceptionEncoder protocol/base class
  representations.py      # Method A (RawPixels), B (SensoryLens variants), C (SpatialGrid variants), D (TemporalHistory)
  robustness.py           # Stage 3 only: deterministic nuisance & meaningful perturbation functions on uint8 RGB
  labels.py               # Runs in .venv-gym collector side ONLY: builds label dicts from RAM/rewards (never imported by representations.py)
  collect_dataset.py      # Runs in .venv-gym collector side: episode collection -> data.npz + separate labels.npz + manifest.json
  splits.py               # Episode-disjoint split manifest loading/validation (no frame-level splitting)
  probes.py               # Closed-form linear ridge & random-feature nonlinear ridge probes; common targets; bootstrap stats
  run_offline.py          # Stages 1–3 CLI driver (--experiment p1_1|p1_2|p1_3|p1_4|p1_5) -> results/perception/... logs & tables
  mfec_adapter.py         # ExternalKeyMFEC(MFEC): reuses stock MFEC learning/lookup math, key source swapped only
  run_mfec_eval.py        # MFEC-on-Pong validator (validation grid selection and/or frozen test-seed evaluation)
configs/
  perception/
    p1_default.yaml       # P1 offline config schema (collection seeds/splits, representations, probe grids, metrics)
    mfec_stage4.yaml      # MFEC-on-Pong shared settings + frozen per-arm selected configs written before test seeds
tests/
  perception/
    test_representations.py
    test_data_separation.py
    test_probes.py
    test_robustness.py
    test_splits_no_leakage.py
```

Why run collection in `.venv-gym` and offline encoding/probes in agent `.venv`?
- `environments/pong_worker.py` (PIL resize + frame-skip max-pool + ALE RAM) lives in `.venv-gym` (`gymnasium`, `ale_py`, `PIL`, `numpy` present; `torch` is **not** required for collection — `data.npz` and `labels.npz` store NumPy arrays).
- Agent `.venv` has `torch 2.11.0+cu128` (CUDA on RTX 5050) + `matplotlib` for fast batched GPU encoding and closed-form GPU ridge solves. `perception/collect_dataset.py` imports only NumPy/PIL/gymnasium/wrappers (no torch required); `perception/representations.py`, `probes.py`, and `run_offline.py` run in `.venv`. A single shared pure-NumPy preprocessing helper (or `uint8` observations passed straight to `SensoryLens` which calls `rgb_to_gray`) guarantees **bit-identical** observations between collection and encoding because observations are saved as the exact `uint8 (64,64,3)` arrays returned by the environment wrapper and encoded offline from those saved arrays — both methods process literally identical bytes.

---

## 3. Data structures & interfaces

### 3.1 Perception output (adapted to GAR conventions)

```python
@dataclass
class PerceptionOutput:
    state: torch.Tensor                      # [B, d_out] float32 (or [d_out] when unbatched)
    sensory_features: torch.Tensor | None    # e.g. f_tilde for lens-based methods (diagnostic only)
    spatial_features: torch.Tensor | None    # unflattened or pooled spatial grid when applicable
    temporal_features: torch.Tensor | None   # delta/history summary features when applicable
    metadata: dict                           # {"representation_method", "feature_dimensions", "processing_time_ms"}
```

- `PerceptionEncoder` protocol:
  - `name: str`, `state_dim: int` (fixed at construction after fit)
  - `fit(train_obs: np.ndarray, train_actions: np.ndarray | None = None, train_valid: np.ndarray | None = None) -> None` — fits filters/normalization **exclusively** on training-split observations. (Only `SensoryLens.freeze_from_grays` needs transitions; see §4 for exact fitting records.)
  - `process(observation: np.ndarray | torch.Tensor, history: Sequence[np.ndarray] | None = None) -> PerceptionOutput` — pure function of `observation` and supplied `history` (`history` contains **only** prior observations `o_{t-1}, o_{t-2}, ...`, never current action or reward).
  - `encode_episode(obs [T,64,64,3]) -> np.ndarray [T, state_dim]` — vectorized offline encoding of one episode's frames with strictly causal per-frame history.
  - `state_dict()` / `load_state_dict(sd)` — tensor-only dict so fitted encoders can be saved/loaded (`torch.save` / `torch.load(..., weights_only=True)`) and hashed.

### 3.2 Experience dataset record (stored on disk in two separate files)

`data.npz` (**encoder-accessible** — the only file `run_offline.py` hands to encoders):
- `obs` `uint8 [N, 64, 64, 3]` — exact output of `FrameSkipWrapper` (`rgb` agent observation).
- `action` `int64 [N]` — reduced action chosen at step `t` (in `[0, 3]`).
- `reward` `float32 [N]` — scalar reward received on transition `(o_t, a_t) -> o_{t+1}` (sum over the 4-frame skip).
- `next_obs` `uint8 [N, 64, 64, 3]` — exact post-transition observation `o_{t+1}` (`obs` and `next_obs` linked by episode-index adjacency; stored explicitly per spec for transition prediction clarity — disk cost ~0.5 GB compressed).
- `terminated` `bool [N]`, `truncated` `bool [N]`.
- `episode_id` `int32 [N]` (globally unique across train/val/test), `step_in_episode` `int32 [N]` (0-based post-reset decision index).
- `split` — not stored per-row as a single tag array alone; canonical split membership is defined by **`splits.json` mapping `split -> sorted list of episode_id`**, cross-checked to be disjoint with union = all episodes.

`labels.npz` (**evaluation-only** — loaded only by label/evaluation code, never by encoders):
- `ball_x` `float32 [N]`, `ball_y` `float32 [N]` — native-court pixel coords mapped from `RAM[49], RAM[54]` (also report and pre-declare coordinate convention: **64×64 observation coordinates** `x_64 = (x_native) * 64/160`, `y_64 = (y_native) * 64/210`, with exact mapping constants calibrated on training-split pixel observations and reported). Primary position metrics use **64×64 observation coordinate units (pixels of the 64×64 frame)** so tolerances compare directly to the observation grid.
- `ball_present` `bool [N]` — `True` iff ball is in play (`serve_timer == 0` and valid non-serve RAM ball registers).
- `our_paddle_y` `float32 [N]`, `cpu_paddle_y` `float32 [N]` — vertical center positions in 64×64 pixel units (player `RAM[51]`, CPU `RAM[50]`, linear mapping calibrated & verified against native sprite pixel rows on a subset of training observations with MAE < 0.5 px assertion before dataset freeze).
- `vx` `float32 [N]`, `vy` `float32 [N]` — ball velocity per decision interval `(pos_{t+1} - pos_t)`? Careful with convention — pre-declared exact convention below.
- `vx_sign` / `direction_4way` `int8 [N]` — discrete motion labels on velocity-valid transitions (`+1`/`-1` for `vx` and `vy`; 4-quadrant class `{0,1,2,3}` in `[0, π/2)`, etc.).
- `vx_valid` `bool [N]` — transition `t -> t+1` velocity is well-defined (both frames in play, no score reset inside the interval).
- `cpu_score` `int32 [N]`, `agent_score` `int32 [N]` — cumulative point counts derived from exact environment scalar rewards (`sum` of `-1` rewards / `+1` rewards since episode start).
- `score_event_next` `bool [N]` — transition `t` produced nonzero `reward` (`r_t != 0`); `paddle_or_wall_bounce` `bool [N]` — velocity direction reversal without score event during interval.
- `next_ball_x`, `next_ball_y`, `next_our_paddle_y`, `next_cpu_paddle_y`, `next_vx`, `next_vy` — pre-aligned common ground-truth targets for transition `t` (`t -> t+1`), valid masks included (`next_pos_valid`, `next_vel_valid`).

**Exact temporal indexing convention (documented and unit-tested):**
For transition index `i` within one episode:
- `o_t = data.obs[i]` is the observation returned by `env` before choosing `a_t` (post previous step, or post reset for `step_in_episode == 0`).
- `a_t = data.action[i]`, `r_t = data.reward[i]`, `o_{t+1} = data.next_obs[i]` is returned by `env.step(a_t)` (4 raw frames advanced unless episode terminated early).
- Therefore transition targets `next_ball_x[i]` etc. equal label values at `(o_{t+1})` (i.e. labels of `next_obs`), and transition velocity target over `o_t -> o_{t+1}` is `v_from_t_to_next[i] = pos_{t+1} - pos_t` (in 64×64 pixels per 4-frame decision interval) valid iff `vx_valid_transition[i]`. Instantaneous velocity **at state `o_t`** for H3 current-state velocity estimation is `(pos_t - pos_{t-1})` (displacement leading into `o_t`, computed from ground-truth positions at `t-1` and `t`) with `vel_valid[i]` requiring `step_in_episode >= 1` and no serve/score boundary between `t-1` and `t`.
- Distinguishing these two clearly prevents off-by-one target leakage: in H3 (`velocity at o_t`), target uses displacement **already observed up to `o_t`** (causal, never `o_{t+1}`!). In H4/P1.5 (`predict next state given (z_t, a_t)`), target is displacement into `o_{t+1}`. **Unit test asserts H3 targets never touch `o_{t+1}` labels.**

---

## 4. Representation methods (exact definitions)

### Method A — Raw downsampled grayscale pixels (`RawPixelsEncoder`)
- Input: `uint8 (64,64,3)` observation.
- Step 1: exact `rgb_to_gray` → `(64,64)` float32 in `[0,1]`.
- Step 2: documented fixed spatial average downsampling (no learned filters):
  - **A_16 (primary, dimension-matched to `f_tilde`):** non-overlapping `4×4` pixel blocks average-pooled (`(64,64) → (16,16)`) via `F.avg_pool2d(gray, kernel_size=4, stride=4)` → flatten **256-d** float32. Spatial block centers align regularly with a 4-px pitch across the whole image.
  - **A_32 (secondary, higher-resolution raw reference):** `2×2` pixel average pooling → `(32,32)` flatten **1024-d** float32. Used to test whether representation size reduction vs a less-compressed raw grid costs position accuracy.
- Fit: no parameters (`mu_f` none). Metadata reports fixed method and zero fitted parameters.

### Method B — Existing GAR Sensory Lens (`SensoryLensEncoder`), evaluated explicitly in three named variants
All three share one `SensoryLens` instance whose `F` is fitted **only on training-split observations**:
- **Lens fitting provenance (pre-registered):** follow `GAR1` warm-up distribution faithfully but sourced **only from training split**:
  - Take the first **2,000 non-episode-boundary-crossing transitions** in a fixed, pre-declared training-subset stream (concatenation of training episodes in ascending `episode_id` order, exactly as `run_shared_warmup` does — stop taking pairs when `terminated or truncated` for `M_delta` just as `lens.freeze_from_grays` does; for `s_0` use first 2,000 `gray_t` frames).
  - Call `lens.freeze_from_grays(records)` unchanged → frozen `F` `(16,64)` and `mu_f, sigma_f` computed by GAR's exact code (`mu_f`/`sigma_f` over `g_t` and `g_next` of those 2,000 training records).
  - Freeze on CPU/GPU deterministically and record `lens_sha256` and dataset SHA-256. Since lens fitting uses only 2,000 of the ~50,000 training transitions, all training/validation/test splits remain cleanly disjoint (filter fitting sees **only training** frames).
- Variants (all derived from the exact same frozen `SensoryLens`, never modified):
  1. **B_f (`f_tilde`, 256-d):** pure single-frame `lens.f_tilde(obs)`. Cleanest test of the spatial/patch filter bank alone without temporal leakage.
  2. **B_z (`z_t`, 512-d):** `lens.build_z(f_t, prev_f_tilde)` — exact state input GAR-1's Rule Book consumes. History `prev_f_tilde` is taken from `o_{t-1}` **within the same episode only** (`0` at `step_in_episode == 0`). Label clearly in all tables that B_z includes `Δf`.
  3. **B_k (`k_t`, 512-d unit norm):** `lens.build_key(z_t, ...)` with default switches (`use_rhythm_traces=False`, `use_cycle_tags=False`) — exact lookup key GAR-1's Scrapbook/MFEC use, showing the effect of L2 unit-norm scaling. (Default switches `use_ctrl_filters/use_rhythm_traces/use_cycle_tags` all `False` so `F` shape and semantics are stock GAR-1.)

### Method C — Spatial organization variants (Stage 2 ONLY after P1.1 validated)
Start from the **same frozen `F`** and `p_hat` as Method B (`lens.patch_contrast_norm` + `einsum` with `lens.F`, computed in `perception/representations.py` without touching `gar/core/lens.py`). Normalize with each variant's own training-split mean/std (standardizing on training observations only, clipped to `±5` as in GAR-1 so scale stays comparable):
- **C_2x2 (64-d):** average pool `15×15` response maps to `(2, 2)` per filter → `16 × 4 = 64` dims. Tests aggressive coarse spatial binning (larger bins, more blur, smaller size).
- **C_4x4_disjoint (256-d):** non-overlapping spatial bins on the 15×15 patch grid (rows/cols split into 4 contiguous blocks with zero overlap — exact index partitions `[0:4], [4:8], [8:11], [11:15]` — explicit slice-mean, size 4/4/3/4 grid cells — so bins do **not** share patches unlike stock `adaptive_avg_pool2d`, while keeping **256-d** dimension identical to `B_f`!). Cleanest apples-to-apples test of whether overlapping vs disjoint spatial pooling at fixed dimension matters.
- **C_8x8 (1024-d):** average pool `15×15` to `(8, 8)` per filter → `16 × 64 = 1024` dims. Tests finer spatial localization at 4× feature size (paired with `A_32` at 1024-d to compare dimension-matched raw vs spatial filter maps).
- **Why no global pooling or semantic object detector:** brief forbids semantic object detection and large learned vision models at this stage; pure spatial pooling of frozen filter responses is minimal and directly answers H2.

### Method D — Temporal history representation (Stage 3, builds on best validated single-frame representation)
Choose base single-frame representation `s(o)` = validated winner from P1.1/P1.2 (pre-declared selection rule in protocol: best single-frame validation position MAE under linear+nonlinear average, chosen before running P1.3). Temporal history `history = [o_{t-m+1}, ..., o_{t-1}]`:
- **D_concat_k (history concatenation, window `k ∈ {2, 4}` frames):**
  `z_t = concat(s(o_{t-k+1}), ..., s(o_t))` with dimension `k · d_base` (at episode start where `step_in_episode < k-1`, pad left by repeating `s(o_0)` or zero-padding? **Pre-declared deterministic padding rule:** pad missing earlier frames with `s(o_0)` (repeat earliest frame of the episode) so no cross-episode leakage occurs and history length is fixed; `vel_valid` already masks out the very first frames of each episode for velocity scoring where needed — even cleaner: evaluate H3 on frames with `step_in_episode >= k_max - 1 = 3` so padded frames are never even scored for velocity!). Zero-pad alternative unnecessary — evaluate velocity on `step_in_episode >= 3` so history is fully real within episode for all `k ∈ {2,4}`.
- **D_delta_k (feature delta stack, window `k ∈ {2, 4}` frames):**
  `z_t = concat(s(o_t), s(o_t) − s(o_{t-1}), ..., s(o_t) − s(o_{t-k+1}))` — dimension `k · d_base` (or `s(o_t)` plus `(k-1)` consecutive step deltas — specify exactly `concat(s_t, Δs_t, Δs_{t-1}, ..., Δs_{t-k+2})` where `Δs_j = s(o_j) − s(o_{j-1})`, dimension `k · d_base`), capturing both current position and recent motion over `k` frames.
- Evaluated strictly on `step_in_episode >= 3` (full real history for `k ≤ 4`, no padding ever scored), compared against single-frame `s(o_t)` on the **exact same evaluated frames**.
- **Action/reward firewall:** `history` contains observations `o` only. Current `a_t` and reward `r_t` are never passed. (Previous actions as belief-state input are explicitly deferred out of P1 scope unless separately pre-registered later.)

---

## 5. Closed-form probe and predictor architecture (zero backpropagation anywhere)

Both evaluation probe types use closed-form ridge regression solved directly by linear algebra on training data — **no gradient descent, no backpropagation, no stochastic optimizers**, aligned with GAR's non-backprop principles.

Let `Φ(X)` be features derived solely from training representations:
1. **Linear probe (`LinearRidgeProbe`):**
   - Inputs: standardized `z` using training mean & std (`(z - mu_train)/(sigma_train + 1e-6)`), augmented with intercept `1` → design matrix `X_aug` `[N_train, d + 1]`.
   - Solve `(X_aug^T X_aug + λ I) W = X_aug^T Y` via `torch.linalg.solve` on float64 (for numerical stability) on GPU/CPU. `I` leaves intercept unpenalized (`I[0,0] = 0` when using centered target or explicit mask).
   - Parameter count: `(d + 1) * d_out`.
   - Hyperparameter `λ` selected from pre-declared grid `[1e-3, 1e-1, 1.0, 10.0, 100.0]` (scaled by `N_train / N_ref` or standardized by feature variance — with standardized inputs, `X^T X` diagonal ≈ `N_train`, so grid `[1e-2 * N, 1e-1 * N, N, 10 * N]` is scale-free — specify exact scale-free grid `λ ∈ {0.01, 0.1, 1.0, 10.0} × N_train` selected on **validation MAE**, never test).
2. **Nonlinear probe — Random ReLU Features + closed-form ridge (`RandomFeatureRidgeProbe`):**
   - Fixed random projection matrix `W_rf` of shape `(d_in, H_probe)` drawn from `N(0, 1/√d_in)` with a fixed probe seed (shared across all encoders at a given `H_probe`), plus random bias `b_rf ~ U(-1, 1)` scaled by train feature norm? Keep simple & standard: `h = relu( (z_std @ W_rf) / sqrt(d_in) + b_rf )` with fixed `b_rf ~ N(0, 1)` seeded per `H_probe` (identical for all representations with same `d_in`? Different `d_in` uses same generator seed so weights are drawn deterministically per method and reported — capacity is controlled by **`H_probe` hidden units**, giving parameter count `(H_probe + 1) * d_out`).
   - Capacity control: pre-declared common hidden budget **`H_probe = 512`** for all representations in primary comparison (so every nonlinear probe has identical parameter count `(512 + 1) * d_out`!), plus a matched-parameter variant `H_probe` adjusted if needed — keeping primary fixed `H_probe = 512` for all encoders makes parameter count literally identical across all methods regardless of `d_in` (input projection weights `d_in × H_probe` differ with `d_in`; report both total weights `d_in*H_probe + H_probe + H_probe*d_out` and output-head weights `(H_probe+1)*d_out`, and also run a secondary `H_probe` sweep `{128, 512}` selected on validation). Explicitly report parameter breakdown table per brief.
   - `λ` selected on validation MAE from the same grid `{0.01, 0.1, 1.0, 10.0} × N_train`.
3. **Action-conditioned predictor for P1.5 (`ActionConditionedPredictor`):**
   - Predictor input `input = [z_std, one_hot(a_t)]` concatenation for linear ridge, and for action-interaction capacity: `concat(z_std, one_hot(a_t), z_std ⊗ one_hot(a_t))` (per-action feature blocks: `A` zero-padded copies of `z_std` — parameter count reported explicitly; to keep parameter count comparable across encoders we report linear `[z, onehot(a)]` as primary and per-action linear `[onehot(a) ⊗ z]` at matched regularization grid on validation, and random-feature ridge on `[z_std, one_hot(a_t)]` with `H_probe = 512`). Same predictor families and `λ` selection rule across all encoders; common ground-truth physical targets only.

---

## 5b. MFEC-on-Pong downstream validator (perception/mfec_adapter.py + run_mfec_eval.py)

MFEC (`baselines/mfec.py`) is our practical non-backprop downstream perception validator on Pong. We do **not** copy or rewrite MFEC's learning rule.

### Why subclass rather than modify `baselines/mfec.py` or `gar/core`
Stock `MFEC` hardcodes its own internal `SensoryLens` and `FeatureTracker` inside `act`, `observe`, and `run_shared_warmup`, while **all learning, merging, eviction, kernel lookup, and action selection** are isolated in small methods that take a key tensor `k` directly:
- `_select_action(k)` → calls `_q_values(k)` + random tie-break among exact max ties (seeded `tie_rng`) + epsilon-greedy from `eps_rng` during training.
- `_q_values(k)` → per-action Gaussian kernel weights `w = exp(-(d^2)/(2*sigma_k^2))` over top-`k_neighbors` smallest **cosine distances** `d = 1 - keys @ k` (actions with no notes get neutral `0.0`).
- `_write_mc(k, a, ret)` → nearest-note merge (`d < merge_dist` count-weighted running average of return `Q`, visit `n+1`) or insert / LRU eviction at `max_notes`.
- `_flush_mc_segment(keys, actions, rewards)` → discounted Monte Carlo return recursion `R_t = r_t + gamma * R_{t+1}` per episode, then `_write_mc` for each step.

`ExternalKeyMFEC(MFEC)` in `perception/mfec_adapter.py`:
1. Subclasses `baselines.mfec.MFEC` (so `_q_values`, `_select_action`, `_write_mc`, `_flush_mc_segment`, `_nearest_for_action` are **literally inherited unchanged** — verified in a unit test asserting `ExternalKeyMFEC._q_values is MFEC._q_values`, etc.).
2. Constructor takes `encoder: PerceptionEncoder` (already fitted on training data only), overrides key dimension of preallocated `self.keys` at init (before any write, so `data_ptr` never moves afterward) to `key_dim` from encoder's **L2-unit-normalized lookup key**: `k = r / (||r||_2 + 1e-12)`. L2 normalization is mandatory because stock `MFEC` computes `d = 1 - self.keys[idx] @ k` assuming unit-norm vectors (non-unit norms would break `d >= 0` and distort kernels).
3. Overrides only the *experience-entry* boundary (using worker subprocesses via `environments.worker_client.WorkerClient` so agent `.venv` never imports `gymnasium`):
   - `act(obs)`: obtains `k = normalize_l2(encoder.process(obs).state)` and passes it to inherited `self._select_action(k)` (respecting `self._eval` flag), stores `self._pending = (k, a)`, and returns `a`.
   - `observe(reward, next_obs, terminated, truncated)`: appends pending `(k, a, reward)` to the inherited `_ep_keys`, `_ep_actions`, `_ep_rewards` lists (clearing `_pending`); if `terminated or truncated`, immediately calls inherited `self.end_episode()` which flushes the episode through inherited `self._flush_mc_segment` and resets episode buffers — also resetting the external encoder's episode history state (`encoder.reset_episode()`) so temporal `D` history never crosses episodes.
   - `end_episode()`: flushes pending episode segment via inherited logic if non-empty (guarded so double-flush on terminated transitions cannot happen — only one path flushes per episode, verified by visit accounting unit test `sum(n[:size]) + evicted_visits == total_episode_steps_written`), and calls `encoder.reset_episode()`.
   - `run_shared_warmup_keys(records)`: takes the shared warm-up `(obs, a, r, next_obs, term, trunc)` records, encodes their keys with the **frozen** external encoder while resetting encoder episode history on episode boundaries, and flushes each completed episode through inherited `self._flush_mc_segment`. All arms receive identical warm-up transitions; zero raw experience is retained after warm-up replay.
   - `snapshot_for_eval()` → constructs a fresh `ExternalKeyMFEC` of the same class with a fresh encoder instance loaded from the frozen `encoder.state_dict()`, loads cloned table tensors (`keys`, `Q`, `n`, `last_t`, `size`, `evicted_visits`, `total_updates`), sets `eval_mode(True)`, clears episode buffers, resets encoder episode traces, and seeds `tie_rng` and `eps_rng` to `12345` (matching stock `MFEC.snapshot_for_eval` RNG behavior). Running `act`/`observe` on the snapshot never mutates the training agent or its training encoder.
   - `state_dict()` / `load_state_dict()` overrides serialization so `"encoder"` (`encoder.state_dict()`) replaces `"lens"` while all MFEC table/RNG fields are preserved; compatible with `torch.save` and `torch.load(..., weights_only=True)` (unit-tested round-trip and training-hash purity check).
4. **Golden equivalence unit test:** on Method `B_k` (stock GAR-1 lens keys `k_t`), feeding those exact `k_t` values into `ExternalKeyMFEC` (bypassing its encoder step via a fixed-key encoder stub returning recorded `k_t`) with the same seed, `sigma_k`, `merge_dist`, and episode streams produces **bit-identical `keys`, `Q`, `n`, `size`, and chosen actions** to stock `baselines.mfec.MFEC`. This proves the adapter changes *only* where keys come from and not a single arithmetic operation of MFEC.

### Where MFEC sits in the validation ladder
- **Stages 1–3 (offline):** primary verdicts on H1–H5 use ground-truth probes (fast, controlled, explainable) — MFEC is *not* run inside every probe sweep, avoiding spending hours on training loops for what a 2-second probe already answers.
- **Stage 4 (P1.6 / H6):** MFEC on Pong is the pre-registered practical validation comparing agents that differ **only** in which perception method produces their lookup keys. Stage 4 runs only after offline stages are validated and the researcher approves, with full pre-declared hyperparameter-tuning parity (see `P1_EXPERIMENT_PROTOCOL.md` §H6). It also includes a **stock `baselines.mfec.MFEC` sanity row** so we verify our `B_k` external-key arm reproduces stock MFEC performance.

## 6. Reproducibility and artifact layout

- Encoder and probe seeds: explicit integers per run config (`seed_base = 700`, per-method seed `seed_base + method_index`, fixed seed for random feature matrices across all encoders of same input dim and recorded for differing input dims).
- Every run writes under `results/perception/<experiment_id>/` (git-ignored):
  - `config_resolved.yaml`, `manifest.json` (git commit, `git_dirty`, package versions: `python`, `torch`, `numpy`, `gymnasium`, `ale_py`, `PIL`; dataset SHA-256s; lens SHA-256; code file SHA-256s),
  - `dataset_stats.json` (episode counts, frame counts, action histograms, position histograms/quantiles, ball speed distribution, collision rates, `in_play` fraction per split),
  - `metrics.json` + CSV tables (per-method, per-seed-block, per-episode metrics and episode-bootstrap CIs, latency, memory, parameter counts),
  - `encoders.pt` / `lens.pt` (fitted encoder tensors, `weights_only=True` loadable — small, tens of MB at most),
  - diagnostic PNG plots (`pred vs true` scatter on held-out test episodes, error CDFs, paired distance histograms for P1.4).
- Tracked deliverables in `docs/research/`: `P1_RESULTS.md` (+ small summary CSVs and selected small PNG plots under `docs/research/figures/`, never `.npz` or `.pt`).

## 7. P1.2 addendum — `SpatialSensoryEncoder` and `CosineKNNProbe` (implemented in Stage 2)

Added after Stage 1 (P1.1) completed and was reviewed; all GAR-1 baseline code and P1.1 code remain untouched.

1. **`SpatialSensoryEncoder` (`perception/representations.py`):**
   - Variants: `C_2x2` (`k=2`, 64-d), `C_4x4_disjoint` (`k=4`, 256-d), `C_8x8` (`k=8`, 1024-d).
   - Wraps the exact same frozen `gar.core.lens.SensoryLens` instance configuration (`F` SHA-256 asserted identical to P1.1 `B_f` on the real dataset).
   - Computes unpooled response maps `resp` `[B, 16, 15, 15]` via `lens.patch_contrast_norm(rgb_to_gray(img))` and `einsum("fd,bnd->bfn", lens.F, p_hat)` — identical operations to stock `SensoryLens`, stopping before `lens`'s `4×4` adaptive average pool.
   - Spatial bins are non-overlapping row/column slices from `round(linspace(0, 15, k+1))` (for `k=4`: exactly `[(0,4),(4,8),(8,11),(11,15)]`). Implemented as a single matrix multiplication with precomputed bin-average matrix `M` (`state`/`state_dict` independent of `M` — rebuilt deterministically in `__init__`).
   - Standardization: `mu_c`, `sigma_c` fitted on **Train split observations only** via streaming float64 sums (`fit_normalization_on_episodes`), applied as `clamp((x − mu_c) / (sigma_c + 1e-4), −5.0, +5.0)`.
   - `state_dict()` / `load_state_dict()` saves lens state + frozen `mu_c`, `sigma_c` tensors so evaluation reconstructs exact normalization without refitting. Single-frame causal encoder (`process(observation, history=None)` ignores `history`).
2. **`CosineKNNProbe` (`perception/probes.py`):**
   - Plain Python class holding tensors, all computation under `@torch.no_grad()`.
   - Normalizes query and stored Train feature vectors to unit L2 norm, computes cosine distance `1 − q·x` via GPU matrix multiply in bounded batches (`batch_size=512` queries), and averages the `k` nearest Train targets.
   - `predict_multi_k` computes one `topk(max(k_list))` pass and returns exact prefix means for all candidate `k` values (used for Validation selection of `k ∈ {10, 50, 200}`).
   - Secondary non-backprop diagnostic probe (mimics how MFEC retrieves and averages value from nearby episodic notes); never overrides primary H2 linear/RFF verdicts.

## Layman's terms (plain-English summary)

- This document lays out the blueprint for testing GAR's vision system in its own separate folder (`perception/`) without touching GAR-1's brain or the game environments.
- Every method under test receives the exact same saved game images, and ground-truth answers (where the ball and paddles really are) are kept in a completely separate file that the vision methods can never open.
- We compare simple downsampled black-and-white pixels against GAR-1's existing filter bank (testing both its 256-number single-frame output and its 512-number output that includes frame-to-frame changes), then later test different spatial grid sizes and short picture histories — one experiment at a time, only moving to the next after the previous pipeline checks out.
- To test how well each vision method works, we use "probes" — simple read-out models that learn from the training episodes to guess ball/paddle positions from the vision features. They are solved with direct math equations in closed form (no gradient descent or backpropagation anywhere), have the same model sizes across methods, and are tested once on episodes they have never seen.
