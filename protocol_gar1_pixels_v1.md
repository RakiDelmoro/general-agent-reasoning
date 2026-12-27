# GAR-1 Raw-Pixel Protocol v1 (Pre-registered)

**Status:** Written and committed in Phase A *before any learning experiment*. Amendments after seeing test data require explicit researcher approval and a new versioned protocol file stating what changed and why.

## 1. Given goal and scope

Test whether GAR-1 (non-backpropagating episodic memory + closed-form RLS/LSTD prediction + surprise/event controller) learns online from raw pixels and scalar reward, adapts to A → B → A hidden dynamics changes, distinguishes surprise from novelty, and attributes gains causally to modules. GAR-1's default equations are given; no protocol or architecture change is made silently.

### Pre-experiment implementation clarifications (recorded before any learning experiment)

1. **Pong ALE action names:** in `ale-py` 0.12 (`ALE/Pong-v5` with `frameskip=1`, `repeat_action_probability=0.0`), `get_action_meanings()` returns `['NOOP', 'FIRE', 'RIGHT', 'LEFT', ...]`, where ALE full action 2 (`RIGHT`) moves the right-side player paddle **UP** and full action 3 (`LEFT`) moves it **DOWN** (verified before learning by pixel difference of the paddle columns: after 20 raw steps action 2 occupies y=34..111 vs action 3 y=96..193). Reduced actions `['NOOP','FIRE','UP','DOWN']` therefore map to full ALE indices `[0, 1, 2, 3]` via direct name lookup for `NOOP`/`FIRE` and documented `RIGHT`/`LEFT` fallback for `UP`/`DOWN`. Hidden A → B → A swap exchanges reduced indices 2 (`UP`) and 3 (`DOWN`).
2. **MiniGrid fixed layout and action enum:** MiniGrid 3.3 `env.reset()` with no seed generates a **new** random FourRooms layout (verified by three differing `grid.encode()` SHA-256 hashes). Fixed layout mode therefore calls `env.reset(seed=12345)` on **every** episode reset (verified bit-identical grid hash across resets); `random_per_episode` draws from scorer `PCG64(seed + 200000)`. MiniGrid `actions` is an `IntEnum` (`left=0, right=1, forward=2`), accessed by key `['left']`, `['right']`, `['forward']` with `.value`. Default `MiniGrid-FourRooms-v0` has `max_steps=100` (time limit `truncated=True`, goal `terminated=True` with positive reward `1 - 0.9*steps/max_steps`).
3. **Worker transport:** child workers run under each venv's own interpreter launched by `subprocess.Popen` (`start_new_session=True`) communicating over localhost TCP sockets with length-prefixed pickle frames. Cross-version `multiprocessing` spawn from Python 3.12 to 3.13 was rejected because spawn overwrites child `sys.path` with the parent's stdlib paths before target import (`_random` ABI mismatch). TCP transport has per-command `settimeout`, length-prefix framing, startup handshake, traceback forwarding, and process-group cleanup. It is functionally equivalent to the allowed TCP option in the brief.

## 2. Hard constraints and information firewall

- Inputs to every agent and baseline: `rgb` (`uint8`, shape `(64, 64, 3)`), scalar `reward` (float), `terminated` (bool), `truncated` (bool). No `info` dicts, RAM, positions, velocities, task/layout IDs, domain labels, switch timestamps, or episode counters.
- No backpropagation, gradient optimizers, `requires_grad=True`, `nn.Parameter`, pre-trained weights, learned encoders, oracle physics, or hand-coded game heuristics inside `gar/` or any baseline.
- Pixel source is the native raw RGB screen: ALE `obs` from `reset`/`step`, Mario `obs` from `reset`/`step` (raw NES screen `(240,256,3)`), MiniGrid `env.render()` (`rgb_array`), resized with Pillow `BILINEAR` to `(64,64,3)` inside the worker. Frame skip: 4 for Pong/Mario, 1 for Maze; for `skip > 1`, elementwise max-pool uint8 luminance over the last up-to-2 executed raw frames and replicate to 3 channels. Rewards are summed over executed raw steps of the skip window.
- Agent action sets: Pong 4 actions `['NOOP', 'FIRE', 'UP', 'DOWN']` mapped by name from `get_action_meanings()`; Maze 3 actions left/right/forward mapped by key from MiniGrid `actions`; Mario 6 button combinations `[], ['right'], ['right','A'], ['A'], ['right','B'], ['right','A','B']` encoded via verified NES button bitmasks or `JoypadSpace`.
- Bellman bootstrap factor is `1 - float(terminated)`: never bootstrap through `terminated=True`; bootstrap through time-limit `truncated=True` when `terminated=False`. Motion features never bridge episode boundaries.

## 3. Shared warm-up and frame accounting

- For each `(env, seed)` the runner generates **one** shared warm-up file `results/shared_warmup/<env>_seed<S>.npz` using uniform random actions from a scorer NumPy PCG64 generator seeded `seed + 300000`, with a fresh env reset and exact recorded `(rgb_t, a_t, r_t, rgb_next, terminated, truncated)` tuples including exact episode boundaries. Exactly 2,000 decision transitions are recorded. File SHA-256 is logged.
- Every arm exposes `run_shared_warmup(records)` (a no-op for non-feature null priors) and replays this file **before** live post-warm-up environment interaction. GAR-1's lens freezes at decision 2,000 (PCA static filters + generalized eigenvalue dynamic filters, optional action-conditioned filters if enabled, pooled feature mean/std), performs one sequential causal warm-up replay into Rule Book and Scrapbook, calibrates `noise2` and `EMA_lev`, resets short-term traces and `prev_f_tilde`, and deletes all raw warm-up frames immediately. Lens `(F, mu_f, sigma_f)` hashes are logged and asserted identical across feature arms of the same `(env, seed)`.
- **All primary budgets count POST-WARM-UP live environment frames**, measured exactly by summing scorer `raw_frames_advanced` after `run_shared_warmup` finishes. Warm-up raw frames (≈ 8,000 on Pong/Mario at skip 4, 2,000 on Maze at skip 1) are reported separately, never mixed into the budget curve. Agent decision steps are reported alongside raw frames.
- Live environment starts after warm-up with `env.reset(seed=seed + 500000)`; episode resets use deterministic derived seeds `seed + 500000 + episode_index`. Fixed Maze layouts use `fixed_layout_seed = 12345` (or the verified seeding call that keeps MiniGrid grid encoding bit-identical, logged and tested).

## 4. Pre-registered seeds, budgets, schedules, and baselines

- **Validation seeds:** `[101, 102, 103]` — the only seeds usable for calibration/threshold selection.
- **Test seeds:** `[0, 1, 2, 3, 4]`; Phase C/D use `[0, 1, 2]` first and add `[3, 4]` only if wall-clock budget allows, reporting exact `n_seeds` per cell. Phase E requires `[0, 1, 2]` minimum (5 preferred).
- **Budgets (post-warm-up raw frames):**
  - Pong and Mario: `25,000`, `50,000`, `100,000`, `250,000` (Mario wall-clock permitting per phase cap; report completed cells).
  - Maze (`frame_skip=1`, so raw frames == decision steps): `5,000`, `10,000`, `25,000`, `50,000` via `eval.maze_checkpoints_steps`.
- **Greedy evaluation:** at each checkpoint, `snapshot_for_eval()` in `eval_mode(True)` runs 5 complete greedy episodes on 5 persistent separate eval worker instances, reset with fixed seeds `[7000, 7001, 7002, 7003, 7004]` (identical across arms and budgets). Snapshot has `eps=0`, count bonus 0, zero learning/memory/lens updates, reset traces, deterministic CEM seed `12345`, and (for tie-broken baselines) seeded tie-breaking.
- **Schedules** (switch RNG is scorer-only NumPy `PCG64(seed + 100000)`, logged to `switch_log.csv`, never sent to agent):
  - `stationary`: identity permutation throughout (`A → A → A`).
  - `aba_switch`: total decision step (including warm-up) `t1 ~ UniformInt[15000, 20000]` applies B swap — Pong `UP ↔ DOWN`, Maze `LEFT ↔ RIGHT`, Mario reduced action 1 (`['right']`) ↔ action 2 (`['right','A']`) — and `t2 = t1 + UniformInt[15000, 20000]` restores identity (`A → B → A`). Ground-truth switch decision steps, cumulative live raw frames, and perm IDs are logged.
- **Baselines (no strawmen; same pixels, reduced actions, frozen lens features where applicable, 20,000-note capacity):**
  1. `MFEC`: per-action episodic store on frozen `k_t`, episode-end Monte Carlo returns (`gamma=0.95`) merged by running mean `Q` within `merge_dist` or LRU-evicted; Gaussian K=10 lookup (`sigma_k`), uncovered action value 0.0, random tie-break among exact maxima, training `eps=0.05` and eval `eps=0`.
  2. `Pure_RuleBook_RLS`: GAR-1 with `policy.use_memory=false` (`beta=0`).
  3. `Pure_Scrapbook`: GAR-1 with `model.use_rulebook=false`, `policy.force_beta=1.0`, `referee.use_surprise_plasticity=false`, `use_chapter_tags=false`, `use_consolidation=false`.
  4. `no_surprise_no_consol` and `no_surprise_with_consol`: GAR-1 with `referee.use_surprise_plasticity=false`, `use_chapter_tags=false`, and consolidation off/on respectively.
  5. Extra nulls: `Random` (uniform random in train and eval, deterministic per snapshot/eval episode index); Mario `RunRightPriorSample` (weights `[0.0, 0.3, 0.25, 0.1, 0.35, 0.3]/1.3`) and `RunRightPriorArgmax` (always action 4).
  6. `CleanKNN_HC`: frozen pixel keys only (no RAM/`x_pos`/`dx`), per-action merged immediate reward mean and `p_death = mean(terminated)` (`merge_dist`, cap 20,000), K=5 inverse-distance (`1/(d+0.05)`) lookup, `score(a) = pred_r - 4*pred_death`, uncovered score 0.0 with random tie-break, flat `eps=0.05` train / `0` eval. Differences from any reference live script: no coordinate/delta term, no duplicate rows, no synthetic death copies.
- **One-factor ablations** from frozen config (off/on pairs; never lock modules on by fiat): planning, consolidation, chapter tags, fixed `force_beta=0.5` vs adaptive trust blend, rhythm traces, cycle tags, `use_ctrl_filters`, `confidence_gate_in_referee`. `use_ctrl_filters` changes `n_filters` 16 → 24 (`d_z` 512 → 768, key dims change accordingly); if it wins, run a pre-registered dimension-matched control with 24 non-control extra static/random filters.

## 5. Pre-registered hypotheses

- **H1 (Core beats null and smooth-only baselines on Pong):** GAR-1 core (frozen config, planning off, optional tags/traces off) achieves higher greedy episode return at matched raw frame budgets (100k and 250k post-warm-up raw frames) than Random and Pure_RuleBook_RLS, and is competitive with MFEC on the same frozen keys.
- **H2 (Surprise plasticity earns its place on A → B → A):** On Pong with hidden `UP ↔ DOWN` A → B → A permutations (same reward rule, familiar scenery), Surprise-plasticity ON beats `NoSurprise` on post-switch greedy return recovery / post-switch greedy return at matched budgets, while keeping false Surprise time fraction low on stationary `A → A → A` streams (report exact stationary Surprise time % and chapter count).
- **H3 (Confidence gating prevents false surprise on new scenery):** `confidence_gate_in_referee=True` produces fewer false Surprise openings / chapter tags than `False` on streams with unchanged physics but new visual situations (Maze `maze_layout_mode='random_per_episode'` and novelty overlays), while still detecting true A → B → A physics permutations.
- **H4 (Module honesty):** Planning, consolidation, chapter tags, rhythm traces, cycle tags, ctrl filters, and confidence gating each get an on/off ablation. Modules that do not beat their off-switch twin across seeds beyond seed spread are reported as unhelpful and dropped from the default configuration (via a versioned frozen config/report, not silent edits to default GAR-1).
- **H5 (Mario honest floor):** On pixel-only `SuperMarioBros-1-1-v0`, GAR-1 (best config surviving Phase C/D ablations, hashed into `configs/gar1_mario_frozen.yaml` before Mario test runs) compared against MFEC, CleanKNN_HC, both RunRightPrior controls, and Random at identical NES raw frame budgets **beats Random, RunRightPrior, and CleanKNN_HC on scorer game metrics** (game `score`, `progress_max`/`x_pos` distribution and `flag_get` rate). Success is **not** defined as clearing World 1-1. Native Mario reward is dense-shaped and labeled as such on every table; game score/progress are primary. Never headline a single best episode.

## 6. Primary metrics and statistical reporting

- Pong: greedy episode game return (points, equal to summed ALE reward) mean ± std and min–max across seeds; A → B → A post-switch recovery/return at matched raw budgets; stationary Surprise fraction (% steps in mode 1), Surprise opening count, and chapter tag count.
- Maze: greedy goal-reached rate, steps-to-goal (on goal-reaching episodes and all-episode survival summaries), mean return, and false Surprise openings/chapter tags on `random_per_episode` and A → B → A streams. Noisy-TV control: scorer overlays a fixed-position 12×12 independent random-pixel patch in one corner of agent RGB after observation creation, identically for all arms, leaving game dynamics untouched; report task return and whether state visits cluster on overlay-only changes.
- Mario: scorer game `score` mean and median, `progress_max`/`x_pos` median, IQR, p90, max, `flag_get` rate, death rate, plus shaped return separately labeled; always with RunRightPrior and Random side-by-side.
- Every table reports `n_seeds`, post-warm-up raw frame budget, decision steps, mean, std, min–max, short config SHA-256, git commit hash, reward mode, and warm-up protocol note. Every phase report includes `## Negative & Null Results` and `## Limitations`.

## 7. Kill / decision rules

- If GAR-1 core fails to beat **both** Random and `Pure_RuleBook_RLS` on Pong at 100k and 250k raw frames → **STOP** adding optional modules or starting Mario sweeps. Diagnose representation / credit assignment and report honestly to the researcher first.
- If Surprise ON ≤ Surprise OFF on A → B → A post-switch performance **or** causes heavy false-alarm plasticity on stationary Pong → report Surprise gating as unhelpful for that setting; do not tweak thresholds on test seeds to manufacture a win.

## 8. Anti-self-deception, provenance, and invalidation

- Guess before update on every step; `act()` never mutates learned weights, Q, memory contents, referee counters, or noise EMAs.
- Preallocated tensor `data_ptr`s never change; `sum(n[:size]) + evicted_visits == total_writes`; merges conserve `sum(n)` exactly.
- Separate seeded CPU generators for warm-up actions, epsilon exploration, CEM, tidy sampling, and tie-breaking; enabling planning never alters epsilon draws. Scorer seeds: switch `seed+100000`, warm-up `seed+300000`, live reset `seed+500000`, fixed eval `[7000..7004]`.
- Checkpoints use primitive/tensor-only `state_dict()` loadable with `torch.load(..., weights_only=True)`. `--resume` restores agent state, RNG states, counters, and switch state; live emulator internal state is not serialized, so resume starts a fresh deterministic live episode at derived seed `seed+500000+decision_step` (documented limitation, exact from checkpoint onward for agent/RNG state).
- Failed or invalidated runs are never silently deleted or overwritten: add `INVALID_REASON.txt` (for invalidated results) or `FAILED.txt` with error/traceback, fix under a new commit and new `run_id`. Do not push to GitHub or alter git remotes without explicit instruction.
