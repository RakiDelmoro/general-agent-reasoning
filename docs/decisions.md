# GAR Decision Log

Format: each decision records **Context → Decision → Rationale / tradeoff → Verification**. Newest entries append at the bottom. Decisions that constrain GAR-1's given architecture require researcher approval unless explicitly delegated.

---

## D-001 — GAR-1 default architecture is fixed; experiments use switches and frozen configs

- **Status:** Active (given by researcher).
- **Context:** Research asks whether a specific closed-form agent (lens + Scrapbook + Rule Book + referee + trust-blended policy) achieves online sample efficiency, A → B → A adaptation, surprise/novelty separation, and module-level causal attribution.
- **Decision:** Implement default GAR-1 exactly per specification. Strict YAML loader rejects unknown keys and merges partial overrides over `configs/gar1_default.yaml`. Optional modules are controlled by config switches, never silently locked on. Invalid combination (`model.use_rulebook=False` without `policy.force_beta=1.0` and `use_surprise_plasticity=False`) raises `ValueError` at init.
- **Consequence:** Default equations remain auditable against `docs/architecture.md`. Variant ideas must be proposed behind new off-by-default switches or separate `gar1_variant_<name>.yaml` configs.

## D-002 — Isolated interpreter per environment domain; strict 4-key sensory payload

- **Status:** Active.
- **Context:** Agent needs PyTorch cu128+ (sm_120), Pong/Maze need gymnasium + ale-py + minigrid, and Mario (`nes-py==9.0.1`) needs Python 3.13 while parent runs Python 3.12. Mixing environments risks dependency conflicts and info/RAM leakage.
- **Decision:** Three virtualenvs (`agent_python`, `gym_python`, `mario_python`) recorded in git-ignored `env_paths.json`. Workers communicate only with the parent via `WorkerClient`; every `agent_payload` contains **exactly** `{'rgb', 'reward', 'terminated', 'truncated'}` (`rgb` uint8 `(64,64,3)`). Scorer-only `info` fields, raw-frame counters, grid hashes, and `perm_id` go in a separate `scorer_payload` that the runner never passes to `act`/`observe`.
- **Verification:** `tests/test_firewall.py` (token scan on all `gar/core/*.py`, signature check, spy check) and `tests/test_env_workers.py` (payload contract on all 3 games) pass. Parent process imports zero gym packages.

## D-003 — Worker transport: `subprocess.Popen` + localhost TCP length-prefixed pickle (not `multiprocessing.spawn`)

- **Status:** Active (supersedes initial multiprocessing Pipe + `ctx.set_executable` design).
- **Context:** Initial spawn design from Python 3.12 parent to Python 3.13 Mario interpreter crashed before user code ran: `multiprocessing.spawn` overwrites child `sys.path` with the parent's stdlib paths, so Python 3.13 imported Python 3.12's `random` module and failed on C extension `_random` (`EOFError` on parent handshake). Cleaning `sys.path` inside `_worker_main` was too late because unpickling the target happens earlier.
- **Decision:** Launch workers via `subprocess.Popen([venv_python, "-u", "-m", "environments.worker_protocol", ...], start_new_session=True)` with clean environment (`PYTHONHOME` removed, `PYTHONPATH` set to repo root only). Parent and child communicate over TCP on `127.0.0.1` with 8-byte length-prefixed `pickle` frames, socket `settimeout` deadlines, startup `ready` handshake with full child traceback on failure, and process-group termination on `close()`/exceptions/`atexit`. Child stdout/stderr go to a per-worker temp log file (avoids ALE C++ banner corrupting frame streams and avoids pipe-buffer deadlock).
- **Rationale / tradeoff:** Uses the brief's explicitly allowed TCP option; eliminates cross-ABI spawn issues entirely on both Windows and Linux. Port-file handoff (`bind(0)` chosen port written by child) avoids port-allocation races and stdout parsing. Frame pickle size is bounded (512 MB sanity cap; payloads are ~12 KB RGB).
- **Verification:** 9/9 worker tests pass (determinism, exact payload, Maze layouts, idempotent close, child PID exit via `psutil.pid_exists`); system-wide orphan scan after smoke and resume found 0 worker processes.

## D-004 — Raw pixel source: native `obs` for ALE and Mario; `env.render()` for MiniGrid

- **Status:** Active.
- **Context:** Headless ALE/Mario `render()` can carry display/context overhead or platform quirks, whereas `step()`/`reset()` already return the raw RGB emulator screen.
- **Decision:** Pong uses ALE `obs` (`210×160×3` uint8) and Mario uses `obs` (`240×256×3` uint8) returned by `reset`/`step`. MiniGrid uses `env.render()` (`rgb_array`) (full top-down board RGB). Resize inside worker to `(64,64,3)` uint8 via cv2 `INTER_AREA` if available else Pillow `BILINEAR` (Pillow is guaranteed installed). Frame skip `4` (Pong/Mario) / `1` (Maze); for `skip>1`, max-pool uint8 luminance over the last up-to-2 executed raw frames and replicate to 3 channels; rewards summed over executed raw steps.
- **Verification:** Headless shapes/dtypes verified on smoke probes; worker pixel determinism tests pass on all 3 games. Documented in `docs/protocols/protocol_gar1_pixels_v1.md`.

## D-005 — Pong reduced `UP`/`DOWN` map to ALE `RIGHT`/`LEFT` full actions (indices 2 and 3)

- **Status:** Active (recorded pre-learning experiment).
- **Context:** Brief requested looking up `['NOOP','FIRE','UP','DOWN']` by name in `env.unwrapped.get_action_meanings()`. On installed `ale-py` 0.12.1, `ALE/Pong-v5` meanings are `['NOOP', 'FIRE', 'RIGHT', 'LEFT', ...]` — `'UP'`/`'DOWN'` do not exist. Naive direct lookup raised `RuntimeError`.
- **Decision:** Map `NOOP`→0, `FIRE`→1 by name; `UP`→index 2 (ALE `RIGHT`) and `DOWN`→index 3 (ALE `LEFT`) via documented fallback recorded in worker metadata (`resolved_ale_action_names`) and `docs/protocols/protocol_gar1_pixels_v1.md`.
- **Evidence:** Scorer-only pixel diff after 20 raw steps from same reset: action 2 shifts right-side player paddle to y=34..111 (**up**); action 3 shifts it to y=96..193 (**down**). Reduced A → B → A swap `(2,3)` therefore swaps paddle-up/down cleanly.

## D-006 — MiniGrid fixed layout passes `fixed_layout_seed=12345` on every reset

- **Status:** Active (with known evaluation-diversity caveat).
- **Context:** MiniGrid 3.3 `env.reset(seed=None)` re-samples a new FourRooms layout (observed 3 distinct `grid.encode()` hashes on consecutive unseeded resets). Also `env.unwrapped.actions` is an `IntEnum` (`left=0, right=1, forward=2`), and default `MiniGrid-FourRooms-v0` has `max_steps=100`.
- **Decision:** Fixed layout mode calls `env.reset(seed=fixed_layout_seed)` (default `12345`) on **every** reset. `random_per_episode` mode draws reset seeds from scorer `PCG64(seed+200000)`. Action mapping uses `actions['left'].value`, `['right']`, `['forward']` (`[0,1,2]`). Scorer computes `goal_reached = terminated and reward > 0`.
- **Evidence:** Grid hash identical across 3 fixed-mode resets, changes on ≥2 of 3 random-mode resets (`test_maze_fixed_and_random_layouts`). Scorer BFS probe confirmed goal reward formula: at step 6 reward = `0.946 = 1 - 0.9*6/100`, `terminated=True`, `truncated=False`.
- **Tradeoff / open caveat:** Because MiniGrid uses one seed for both layout and agent spawn, fixed mode also fixes spawn position across all resets and eval seeds (`7000..7004` produce identical initial states on fixed layout). For Phase D fixed-layout eval diversity, varying spawn while holding grid fixed would require researcher-approved wrapper behavior; not changed silently.

## D-007 — Generalized symmetric eigenproblem via Cholesky whitening in pure torch

- **Status:** Active.
- **Context:** Spec writes `torch.linalg.eigh(M_delta, M_0 + eps*I)` and `torch.linalg.eigh(S_ctrl, ...)`, but PyTorch's `torch.linalg.eigh` signature is `(A, UPLO='L')` — passing a matrix as arg 2 raises `TypeError`. SciPy is not in the agent environment dependencies.
- **Decision:** Solve `A v = λ B v` exactly via Cholesky factorization `B = L L^T`: `L_inv = torch.linalg.inv(L)`, `C = L_inv @ A @ L_inv.T` symmetrized, `eigh(C)` → eigenvalues/eigenvectors `W`, back-transform `V = L_inv.T @ W` with unit-normalized columns, sort descending by eigenvalue, transpose to filter rows, canonicalize sign so max-`|.|` element is positive.
- **Rationale / verification:** Mathematically identical eigenpairs to `scipy.linalg.eigh(A, B)` without adding SciPy dependency or gradient code. Used in all 2000-step warm-up freezes across 27 passing tests and smoke runs.

## D-008 — Deterministic CPU uint8 grayscale quantization so GAR-1 and feature baselines share bit-identical `k_t`

- **Status:** Active.
- **Context:** GAR-1 initially quantized grayscale on GPU (`rgb_to_gray` on CUDA → round to uint8) while MFEC/CleanKNN converted on CPU in float32. Sub-ULP CPU/GPU differences rounded a few pixels 1 intensity level apart, giving `k_t` drift (~2.7e-4). Warm-up gray stored as uint8 `/255` vs live unquantized float gray would also mismatch freeze vs online feature distributions.
- **Decision:** Canonicalize grayscale for all warm-up records and all live GAR1/MFEC/CleanKNN features as **CPU float32 `rgb_to_gray` → round/clamp to `uint8` → `/255.0` float32** on the target device. Pass `enc["k"]` directly without redundant re-normalization. Advance short-term traces from current-frame `hf_t`/`hs_t` plus `lens.f_tilde(next_gray_u8)` (never `tracker.encode(next_frame)`'s trace, which would double-apply the next frame into `h_fast`). Reset `prev_f_tilde=None, h_fast=h_slow=0` at freeze boundary and episode end.
- **Verification:** GAR1 and MFEC `k_t` bit-identical (`torch.equal == True`, max diff `0.0`) on steps 0 and 1 with matching trace state; lens `(F, mu_f, sigma_f)` hashes equal across GAR1, Pure_Scrapbook, MFEC, and CleanKNN on identical shared warm-up files.

## D-009 — Shared warm-up replay before live loop; budgets count post-warm-up live raw frames

- **Status:** Active (recorded before learning experiments).
- **Context:** Different arms sample different actions during live warm-up, which would give each arm a different frozen lens and unequal early experience. Interleaving warm-up with live stepping also mixes warm-up frames into budget accounting.
- **Decision:** Runner generates one `results/shared_warmup/<env>_seed<S>.npz` per `(env, seed)` using uniform random actions from scorer `PCG64(seed+300000)` with exact `(rgb, a, r, next_rgb, term, trunc)` episode boundaries. Every feature arm calls `run_shared_warmup(records)` before live env reset (`seed=seed+500000`), replaying lens stats, filter freeze, and one causal warm-up pass into books. `run_shared_warmup` loads arrays once from the `.npz` under `with np.load(...)` (fixing an OOM caused by re-decompressing `NpzFile[key]` 2,000 times). Raw warm-up records are deleted (`None` + `gc.collect()`) immediately after replay. Primary budgets sum scorer `raw_frames_advanced` after warm-up only; raw warm-up frames and decision steps are also logged separately.
- **Verification:** Shared warm-up file loads in ~0.48 s; lens hashes identical across arms per seed and asserted by `experiments.run_matrix.verify_lens_hashes`.

## D-010 — Closed-form multi-evaluation via one deep snapshot per checkpoint; fixed eval RNG seeds

- **Status:** Active.
- **Context:** Running greedy evaluation inside training must not mutate learned weights, Q, memory sizes, referee noise EMAs, or training RNG streams. Re-creating snapshots per eval episode would reset tie-break episode counters on baselines like Random so all 5 eval episodes drew from the same episode-0 seed.
- **Decision:** At each checkpoint create **one** `snap = agent.snapshot_for_eval()` in `eval_mode(True)`, evaluate on 5 persistent separate `eval_env` workers at seeds `[7000..7004]`, calling `snap.end_episode()` between episodes to reset short-term traces (and advance per-episode eval seed counters on Random/prior-sample policies). Snapshot seeds `rng_cem` and tie generator to fixed `12345`. Save real observed RGB thumbnails at episode end to `<run_dir>/frames/` for the dashboard.
- **Verification:** `test_eval_purity.py` hashes full training `state_dict()` before and after 1,000 snapshot eval steps (bit-identical), checks snapshot weights/Q/EMAs unchanged, verifies `torch.load(weights_only=True)` round-trip produces identical actions, and verifies 5,000 further training steps never alter lens hash.

## D-011 — Tidy target indexing and count-bonus formula implemented as given, with explicit notes

- **Status:** Active (boundary-of-authority compliance).
- **Context:** Two expressions in the architecture brief contain literal quirks:
  1. Tidy code snippet wrote `q_blend_batch(zb, kb)[1].max(dim=1)`; `q_blend_batch` returns `(q_blend, beta)`, so `[1]` is `beta` (shape `[B]`, `.max(dim=1)` would raise).
  2. Non-planning count bonus adds scalar `count_bonus_eta / sqrt(N_soft + 1.0)` to `scores`, where `N_soft` is a single scalar soft visit count (not per action), making the term constant across actions.
- **Decision:** Do **not** redesign given equations silently:
  1. Use `q_blend_batch(...)[0].max(dim=1).values` (documented resolution of the obvious indexing typo, consistent with warm-up `v_next_max`).
  2. Implement count bonus formula verbatim (scalar addition, argmax-invariant on non-planning policy) and disclose in `architecture.md` that it has no argmax effect in default config. Leave changes to these as proposals only.
- **Consequence:** Behavior is faithful and honest; neither quirk is "fixed" into a different algorithm without researcher sign-off.

## D-012 — Quiet Tidy-Up semantics and `total_writes` accounting clarification

- **Status:** Active.
- **Decision:** Tidy runs in `observe` **after** the current transition's RLS/LSTD/Scrapbook updates when referee triggers it (`STEADY`, `calm_run_len >= h_quiet`, interval elapsed). Merge runs only if memory grew by `>= tidy_min_growth_to_merge` since last tidy. Bellman sweeps compute `v_next_max` for the whole sampled batch **before** writing any `Q` of that round (Jacobi-consistent parallel update). Merges conserve `sum(n)` and `evicted_visits` exactly; `total_writes` remains cumulative historical `learn_transition` calls, so `sum(n[:size]) + evicted_visits == total_writes` holds before cross-note compaction (and across all 50k writes in the unit test) and `<= total_writes` after consolidation reduces note count.
- **Verification:** `test_memory_integrity.py` (50k writes exact accounting, merge visit conservation, convex Q bounds) and `test_no_backprop.py` pass. On Pong smoke, 4 tidies ran with fixed tensor `data_ptr()`.

## D-013 — Bootstrap and motion-delta rules at episode boundaries

- **Status:** Active.
- **Decision:** `term_for_boot = 1.0 if terminated else 0.0`, so Bellman targets never bootstrap through `terminated=True` but **do** bootstrap through pure time-limit `truncated=True` when `terminated=False`. `z_next` for the transition uses `build_z(f_tilde_next, f_tilde_t)` (consecutive pair motion delta within the transition); after `observe`, if `terminated or truncated`, `prev_f_tilde` and traces reset so the next episode never computes motion across episodes. Episode `end_episode()` resets short-term traces only and never touches long-term books or referee noise EMAs.

## D-014 — Exact-math throughput optimizations (masked batched KNN, L2 row chunking, single-sync scout)

- **Status:** Active.
- **Context:** First optimized smoke run measured 78.24 live decisions/sec on Pong GAR1 (target ≥80) with 4 tidy-ups inside the timed loop. Profiling identified per-action `torch.nonzero` CUDA syncs, multiple `.item()` syncs in `learn_transition`, and multi-hundred-MB `[4096, A, size]` temporary tensors during large-batch tidy KNN lookups.
- **Decision (implementation-only, equations unchanged):**
  - Compute per-action KNN in one masked (`+inf` on non-matching action) `topk(min(K, size))` pass; non-matching/padded entries receive exact zero kernel weight. Covered flag = first neighbor finite (exact equivalent to `count_a > 0`).
  - Chunk query rows at `2_000_000 // size` rows so tidy batches fit in L2 cache; single-chunk returns skip final `cat`. Preallocate `_a_arange_3d` once.
  - `learn_transition` uses GPU tensor `n_old` arithmetic without `.item()` for `n`, and online `observe` runs `memory.scout_transition` before model updates, fusing `(e_sq, lev, d1, beta, finite0, pos0, d0)` into one CPU transfer.
- **Verification:** Query outputs vs per-action loop max diff `0.0` (including batches crossing chunks); agent with scout vs classic path over 400 steps had `max W diff = 0.0`, `max Q diff = 0.0`, identical `size`. Full 27 tests passed (227.05 s vs 310.19 s pre-optimization) and Pong smoke measured **81.57 dec/s**.

## D-015 — Virtualenv placement on native ext4 with repo symlinks in WSL (gitignore covers symlinks and contents)

- **Status:** Active (environment-specific; default scripts still use in-repo `.venv` on native drives).
- **Context:** Repo working directory in this container is a 9p mount to Windows `C:\`. `uv` hardlinking from `/root/.cache/uv` fails across filesystems and fell back to full copy of >4 GB CUDA wheels onto 9p (stalled >12 min). Also `git` treats `.venv` symlinks as files, so directory-only ignore rules `.venv/` left symlink entries showing in `git status`.
- **Decision:** Create venvs on native filesystem (`/root/gar_venvs/.venv{,-gym,-mario}`) via uv `--link-mode hardlink` (~25 s install from cache) and symlink `.venv`, `.venv-gym`, `.venv-mario` in repo root. `env_paths.json` points to standard repo `.venv*/bin/python` paths. `.gitignore` covers `.venv*` and `.venv*/**` (both file/symlink and directory semantics), caches, `.devcontainer/`, `results/*` (keeping `results/.gitkeep`), `*.pt`, `*.npz`, etc. `scripts/setup_environments.sh` accepts `GAR_VENV_HOME` for this case.
- **Verification:** `git ls-files --others --exclude-standard` returned `0` (clean `git status`); report PNGs/CSVs verified not ignored. Nothing from `.venv*` or `results/` is committed.

## D-016 — Centralize human-readable records under `docs/`

- **Status:** Active.
- **Context:** Initial scaffold placed `ARCHITECTURE.md`, `protocol_gar1_pixels_v1.md`, and `reports/` at repo root. Researcher requested a senior-engineer layout with one clean documentation tree covering decisions and experiment results.
- **Decision:** Keep root front-door `README.md` plus code/data directories (`gar/`, `environments/`, `baselines/`, `experiments/`, `configs/`, `tests/`, `scripts/`, git-ignored `results/`). Put all durable documents under `docs/`:
  - `docs/architecture.md` (moved from root `ARCHITECTURE.md`),
  - `docs/protocols/protocol_gar1_pixels_v1.md` (moved pre-registered v1 file; filename/version preserved),
  - `docs/decisions.md` (this log),
  - `docs/experiments/README.md` (experiment registry) and one self-contained folder per phase (`docs/experiments/phase-a/{report.md,smoke.png,smoke_summary.csv}`), plus `docs/templates/` for future reports.
  Move `scripts/plot_phase_a.py` to `experiments/plot_phase_a.py` and point outputs at `docs/experiments/phase-a/`. Add `pyproject.toml` with pytest `testpaths` and marker registration. Remove empty legacy `reports/` folder.
- **Rationale / non-goals:** Zero equations or experimental numbers changed by the move; commit hashes in the Phase A report are updated to explain original vs moved paths for full provenance.

## D-017 — Full-word directory and module names (no `exp`/`envs`/`proto` abbreviations)

- **Status:** Active.
- **Context:** Researcher objected to cryptic short directory names such as `exp/` ("what is that exp???").
- **Decision:**
  - `exp/` → `experiments/` (Python package `experiments`: `run_train.py`, `run_matrix.py`, `calibrate.py`, `dashboard.py`, `utils.py`, `smoke_phase_a.py`, `plot_phase_a.py`). Note the distinct purposes: root `experiments/` is runnable harness code; `docs/experiments/` is experiment reports and summary tables.
  - `envs/` → `environments/` (worker package).
  - `environments/worker_proto.py` → `environments/worker_protocol.py` (subprocess module launched as `python -m environments.worker_protocol`).
  - `scripts/setup_envs.{sh,ps1}` → `scripts/setup_environments.{sh,ps1}`.
  - `gar/core/` keeps its name because `GAR` is the project and architecture's proper name (General Agent Reasoning), not a truncated word.
- **Rationale:** Self-explanatory paths for readers and IDE navigation; all imports, `-m` invocations, tests, setup scripts, and docs updated together.

## D-018 — Phase B pre-declared validation calibration; report mechanical label and substantive caveat together

- **Status:** Active (Phase B complete and stopped at gate).
- **Context:** Phase B needed to select `open_thresh`/`close_thresh`/`tau_close` on validation seeds `[101,102,103]` within ~60 minutes. Draft `calibrate.py` had picked lowest stationary Surprise rate without testing post-switch recovery and had budget math exceeding 60 minutes. Protocol test Switch 1 (`t1 ∈ [15000,20000]` total decision steps) would cost ~3.5 min of pre-switch stepping per fresh run, making 12 paired 3-seed A→B runs impossible inside 60 minutes.
- **Decision:**
  - Used Section 1 Rule 7's explicit allowance of "validation switch schedules only": committed `docs/experiments/phase-b/pre_declaration.md` plus rewritten `experiments/calibrate.py` and unit tests in commit `2b2b3b8` **before** any Phase B run. Pre-declaration SHA-256 (`6ff0e917…`) and script SHA-256 are recorded in run outputs. Hard wall cap 56 min (94% launch cutoff for new Stage 3 cells, unlaunched cells logged in `pending_cells`). Test seeds `[0..4]` refused in code.
  - Stage 3 OFF twin toggles only `use_surprise_plasticity` (and `use_chapter_tags=False`, already default), keeping consolidation and `tau_close` fixed; evaluates both `permA` and `permB` greedy returns before and after Switch 1.
  - **After the run:** mechanical rule selected `g3` (`9.51 / 1.4 / 0.0302`, SHA-256 `8353b4c5…`) and emitted `SUPPORTED_ON_VALIDATION`. Inspection showed Surprise ON's `b_gain` was `0.0` on both paired seeds (`n_paired_seeds=2`, deltas `[0,1]`, third seed unlaunched under cap), 0% Surprise activity in `[-500,+500]` around Switch 1 for all runs, and pre-switch returns at `-21` floor.
  - Kept `configs/gar1_v1_frozen.yaml` **byte-identical** (never edit frozen configs or selection rules post hoc). Reported BOTH the literal mechanical label and the substantive negative H2 interpretation prominently at the top of `docs/experiments/phase-b/report.md`, leaving Phase C go/no-go to researcher.
- **Verification:** Frozen SHA verified twice after run and plotting (`8353b4c5…`); default YAML SHA unchanged (`23604cee…`); strict `load_config` round-trip asserted; plots generated solely from logged `.npz` and run JSONs via `experiments/plot_phase_b.py`.

## D-019 — Validation-only Pong diagnosis and bug-fix provenance before Phase C (2026-12-27)
- **Status:** accepted (diagnosis complete, validation seeds only; default GAR-1 and frozen configs unchanged).
- **Context:** Researcher asked for diagnosis after Phase B showed stationary false surprise far above 2% and mechanical grid selection that lacked substantive support.
- **Decision / action:**
  - All diagnosis ran exclusively on validation seeds `101` and `102` (hard `assert_validation_seeds` guard), with read-only `ProbeGAR1` instrumentation proven bit-identical to `GAR1` in `tests/test_diagnose_probe.py`. `gar/core/` and `configs/gar1_v1_frozen.yaml` untouched (SHA-256 `8353b4c582b042088703ea63fe042bf191e5f134f9182365c55247a3fa897d3d`).
  - Iteration 2 of `diagnose_pong.py` had an unconditional schedule bug (`vs` created for all streams and gated by `if vs is not None`), caught by checking pre/post-switch divergence. Its outputs were archived in `results/pong_diagnostics/iter2_vs_bug_archive/` (never deleted) and excluded; Phase B `calibrate.py` was audited and confirmed unaffected.
  - Iteration 3 (`88abe43` pre-launch commit + post-run summary-key fix) produced 6 verified streams with exact `perm_change_log`, 0 pre-switch action differences vs matched stationary runs, and >4,490/4,500 post-switch `e_sq` divergences. All conclusions come from Iteration 3 (`docs/experiments/phase-b/diagnosis_report.md`).
- **Key findings:**
  - Stationary false surprise (6–9.4% mode time) comes from rare long rallies (~16% of steps at 40+ steps after last point have 5–15× higher `e_sq` than the ~84% serve-phase steps that dominate `noise2`).
  - Confidence gate (`conf_rb = EMA_lev/lev`) sits at ~0.97–0.99 (>0.5 on 97–99% of steps), letting 77–81% of stationary alarms pass.
  - True UP↔DOWN swap collapses counterfactual UP/DOWN direction accuracy from 71–78% to 25–37% immediately, but `s_fast` mostly stays below 2.5 (no reliable opening). Recovery to ~70% happens in ~1,000–3,000 steps on BOTH Surprise ON and Surprise OFF (`open_thresh=9.51`) streams because steady RLS (`lambda=0.999`) updates continuously.
  - Greedy returns at ~35–41k raw frames are `-21` (0 pts scored) or `-20` (1 pt scored) across all 36 eval episodes; Surprise ON and Surprise OFF are indistinguishable.
- **Consequences:** H2 on global `e_sq/noise2` surprise is predicted by validation evidence to be unhelpful on Pong. Researcher chooses between Option A (run Phase C as pre-registered to test H1 at 100k/250k and formally score H2 on test seeds) vs an explicitly approved default-OFF variant exploration (Option B/C) before entering test seeds. Any new surprise formula requires an explicit researcher-approved default-OFF variant config/switch; no silent default change is permitted.

## D-020 — Record MFEC 3-seed H1 finding; activate H1 kill rule; gate future diagnostic runs on researcher approval (2026-12-27)
- **Status:** accepted (research record / provenance decision; researcher requested recording MFEC finding as valuable for future research).
- **Context:** After focus cutover completed all 12 stationary H1 runs (4 core arms × test seeds `[0,1,2]`, frozen config `gar1_v1_frozen.yaml` SHA-256 `8353b4c582b0…`, `git_dirty_at_start=false` on every run, bit-identical `lens_sha256` and shared warm-up per seed, `gar/core` byte-identical across the three run commits):
  - `GAR1_frozen` greedy mean at 100k and 250k is `-21.00 ± 0.00` on all 3 seeds (0 points scored in all 15/15 games at 100k and 15/15 at 250k, 30/30 total); loses to `Random` (`-20.40`) by `-0.60` on every seed, ties `Pure_RuleBook_RLS` at 100k (`-21.00`) and 2/3 seeds at 250k.
  - `MFEC` on the exact same frozen keys gets 3-seed means `-18.07, -18.27, -19.27, -18.07` at 25k/50k/100k/250k and beats GAR-1 on every seed at every budget (individual eval episodes up to `-8.0` = 13 points scored).
  - Stationary Surprise false-alarm rate on frozen thresholds is `0.253% / 0.232% / 0.912%` (<2% target) and chapter tags are 0.
- **Decision:**
  1. Formally record **H1 = Falsified** and **pre-registered H1 kill rule = TRIGGERED** (`docs/experiments/phase-c/h1_stationary_report.md` and CSV `h1_stationary_3seed_table.csv`). Do **not** start optional-module ablations, Maze (Phase D), or Mario (Phase E) sweeps without researcher approval after diagnosis.
  2. Allow only the **four already-launched core H2 `aba_switch` runs** (`GAR1_frozen` vs `no_surprise_no_consol` on seeds 0 and 1, launched by focus cutover from pre-committed addendum `84f942f8`) to finish cleanly, then report H2 separately. Rationale: they test a core given switch and inform diagnosis; they do not add optional modules or start new environments.
  3. Preserve the MFEC finding and future ideas in a dedicated, non-default proposal record: `docs/proposals/mfec_findings_and_future_research.md` (indexed in `docs/README.md`). It records: (a) closed-form eigenfilter pixel keys are sufficient for non-backprop Pong learning via episodic Monte Carlo value tables; (b) `beta` Rule-Book dilution alone cannot explain failure (seed 2 had 58.9% memory-dominated steps and median `beta`=1.0 yet scored `-21`); (c) OaK module mapping (MFEC as value/policy and multi-cumulant GVF brain, not model/feature generation) as an external architectural context.
  4. Do **not** edit `gar/core/` or `configs/gar1_default.yaml` / `gar1_v1_frozen.yaml` to imitate MFEC. Future diagnostic runs proposed (P0 offline checkpoint Q/action trace with zero new env frames; P1 pre-registered `Pure_Scrapbook` baseline on stationary seeds 0–2; any MC/n-step variant strictly behind default-OFF variant config) are gated on explicit researcher approval.
- **Verification:** Frozen config SHA-256 verified `8353b4c582b042088703ea63fe042bf191e5f134f9182365c55247a3fa897d3d`; `git diff` of `gar/core` + frozen config across run commits `039c8de2`, `5075624e`, `84f942f8` empty; lens SHA uniqueness count = 1 per seed across GAR1/PureRB/MFEC asserted from `summary.json`.

## D-021 — Phase C core completion, H2 non-support, and Phase C gate stop (2026-12-27)

- **Context:** Following the researcher-approved focus cutover, the focus queue finished with `finished_reason = all_focus_cells_completed` (12/12 cells, 160.4 min) and zero leftover training or worker processes.
- **Results (test seeds only, frozen config `8353b4c5`, shared 2,000-decision warm-up, budgets counted in post-warm-up raw frames):**
  - **H1 stationary (n=3 seeds `{0,1,2}`):** `MFEC` beats `GAR1_frozen` at every budget; `GAR1_frozen` scores `-21.00 ± 0.00` (0 points in 30/30 games) at 100k and 250k, below `Random` (`-20.40`) and tied with `Pure_RuleBook_RLS` (`-21.00` at 100k). **H1 Falsified; kill rule active.**
  - **H2 `aba_switch` (n=2 seeds `{0,1}`):** `GAR1_frozen` vs `no_surprise_no_consol` greedy returns overlap at the 0–1 point floor (`-20.50` vs `-21.00` at 100k in regime B; `-20.50` vs `-20.00` at 250k in restored A). Stationary Surprise time is low (`0.23–0.91%`) and `aba_switch` Surprise time is `0.09–0.13%` (2–3 openings), but Surprise plasticity shows no benefit. **H2 Not Supported** under pre-registered kill rule; thresholds not tuned on test seeds.
  - Frozen lenses verified bit-identical across feature arms per seed and unchanged after freeze; `git_dirty_at_start=False` on all 17 runs. One ~1-minute aborted pre-launch run was archived with `INVALID_REASON.txt` and excluded (never deleted).
- **Decision:** Stop at Phase C gate. Keep Phases D (Maze), E (Mario), and optional ablations blocked. Do not start `Pure_Scrapbook` (P1) or checkpoint trace diagnostics (P0) automatically; both remain proposed in `docs/proposals/mfec_findings_and_future_research.md` awaiting explicit researcher go-ahead. Full report: `docs/experiments/phase-c/phase_c_pong_results.md`.
- **Git provenance note:** per researcher instruction, 24 local unpushed commits were re-attributed to `Raki Delmoro <rakidelmoro@hotmail.com>` and pushed (`7520498..7168f86`); commit hashes changed while file trees stayed byte-identical. Old pre-push hashes remain in `run_meta.json` of already-running cells and are documented as equivalent trees.

> **Path note (D-022, 2026-12-28):** closed-phase reports and proposal records moved from `docs/experiments/` and `docs/proposals/` into `docs/history/`. Entries D-001 through D-021 retain their original path strings as written at the time.

## D-022 — Repository cleanup for milestone-by-milestone research; pivot to Milestone P1 Perception (2026-12-28)

- **Context:** After Phase C closed with H1 falsified and H2 not supported, the researcher directed a clean reset in working tree and records while retaining the core goal (**raw visual stream, online learning, strictly non-backpropagation, sample efficiency**) and narrowing research to **one milestone at a time**, starting with **Perception (P1)**.
- **Decisions:**
  1. Preserve `gar/` (GAR-1 baseline, equations, and `configs/gar1_default.yaml` + `configs/gar1_v1_frozen.yaml`), `environments/` (game workers, wrappers, subprocess protocol), and `baselines/` completely intact. No GAR-1 equation, default, or frozen config was modified. Historical H1/H2 negative results and kill rules are preserved in `docs/history/` and `docs/history/PRIOR_FINDINGS.md` and remain binding on GAR-1.
  2. Cleaned `results/` on disk from **9.4 GB** to empty (only `.gitkeep`), removing large `.pt` checkpoints, `.npz` warm-up caches, and live PNG frame dumps. Saved the complete compact per-run summaries and per-episode greedy eval values to `docs/history/phase-c/run_provenance_index.json` (225 KB, 17 run entries) so reported tables remain auditable. Raw runs remain reproducible from committed code and frozen configs. Older offline-checkpoint proposals from before cleanup are superseded as immediate actions by the milestone-by-milestone Perception plan.
  3. Consolidated closed-phase reports, pre-declarations, diagnosis records, and the MFEC finding proposal under `docs/history/` with index `docs/history/README.md`. Removed superseded one-off phase scripts (`experiments/calibrate.py`, `diagnose_pong.py`, `analyze_pong_diagnosis.py`, `plot_phase_a.py`, `plot_phase_b.py`, `plot_pong_diagnosis.py`, `run_phase_c.py`, `run_phase_c_focus.py`, `smoke_phase_a.py`, `dashboard_server.py`) and their 4 dedicated test files (all recoverable from git history). Retained general harness (`experiments/run_train.py`, `run_matrix.py`, `dashboard.py`, `utils.py`) and removed the `--serve` branch from `dashboard.py`.
  4. Milestone P1 (Perception) runs in **isolated new code** (`perception/` package planned for Stage 1 — not yet implemented at Stage 0) and `docs/research/` documents. All perception experiments use closed-form evaluation probes (linear ridge and random-feature ridge, zero gradient descent / backprop anywhere) and keep simulator ground-truth labels physically separate from encoder inputs.
- **Verification:** `git diff` on `gar/`, `environments/`, `baselines/`, `configs/` is empty; pytest suite run after cleanup with exact counts recorded in commit report.

> **Clean-slate archive note (D-023, 2026-12-28):** entries above quote historical paths (`docs/experiments/`, `docs/proposals/`, `docs/protocols/`, `experiments/`) as written at the time. All of those files were removed from the active working tree in D-023 to start GAR cleanly from Perception and are preserved intact in git commit **`ca8a8f3`** (`git show ca8a8f3:<path>`).

## D-023 — Clean-slate reset to Perception-first research; MFEC on Pong adopted as downstream perception validator (2026-12-28)

- **Context:** Researcher directed cleaning remaining old results/docs/runners further so this repository is treated as the clean starting point of GAR research — starting from **Perception**, milestone by milestone — and asked whether MFEC on Pong is a good way to validate whether perception yields useful state/feature representations.
- **Decisions:**
  1. Removed remaining historical working-tree artifacts from HEAD: `docs/history/`, `docs/protocols/` (old GAR-1 pixel protocol), `experiments/` (old `run_train.py`, `run_matrix.py`, `dashboard.py`, `utils.py` tied to GAR-1 phase matrices), `configs/baselines/` (21 old ablation-arm override YAMLs), and `configs/gar1_v1_frozen.yaml` (old Phase B frozen ablation config). Also removed `run_train`-dependent tests from `tests/test_baselines_and_switch.py` and renamed it `tests/test_baselines_and_config.py` (retaining strict config, lens switch dimension, MFEC/lens-hash parity, and snapshot serialization tests). **Every removed tracked file is preserved unchanged in git commit `ca8a8f3`** and its ancestry; nothing was lost from version history, and `results/` on disk remains clean and empty.
  2. Kept intact and unchanged: `gar/` (including `gar/core/lens.py`, `adapters.py`, and full GAR-1 baseline), `environments/` (Pong, Maze, Mario workers, wrappers, subprocess firewall), `baselines/` (MFEC and other baselines), `configs/gar1_default.yaml`, and `docs/architecture.md` (reference spec for `gar/core`).
  3. **MFEC on Pong adopted as P1's practical downstream perception validator (Stage 4, gated on Stages 1–3 and researcher approval):** MFEC learns by nearest-neighbor kernel lookup on keys and already proved it can score on Pong (`-18.07` vs GAR-1 `-21.00` on identical frozen lens keys) — giving real dynamic range. However, MFEC alone cannot prove full perceptual fidelity, and fixed kernel bandwidths would confound comparisons across representations. Controls pre-registered in `docs/research/P1_EXPERIMENT_PROTOCOL.md` H6: closed-form ground-truth probes remain the primary diagnostic evidence for H1–H5; `ExternalKeyMFEC` subclasses `MFEC` without altering any learning/lookup arithmetic (golden bit-equivalence test vs stock `MFEC` required); all keys L2-normalized; `sigma_k` and `merge_dist` chosen per arm from an equal-budget 4-point scale-free grid on validation seeds `{101, 102}` only before test seeds `[0..4]` run; `n_seeds = 5` and separate persistent fixed-seed greedy eval workers.
  4. Remain stopped at **Stage 0 gate** of Milestone P1. No P1 datasets have been collected and no P1 experiments have been run.

## Archived Pre-Cleanup Proposals (inactive — superseded by Perception-first D-022/D-023)

Ideas below were pre-cleanup candidates and are **not active** under the researcher's milestone-by-milestone Perception-first directive. The MFEC finding file they referenced lives in git commit `ca8a8f3` (`git show ca8a8f3:docs/proposals/mfec_findings_and_future_research.md`); MFEC is instead used as P1's downstream validator (H6) via a clean frozen-encoder protocol. Items below are recorded only as git-history context and require fresh researcher approval before any future consideration:
- OaK-oriented multi-cumulant episodic value/GVF tables (external architectural track documented in the same proposal file; not part of GAR-1 default).

- Per-action soft visit count bonus (replacing scalar `N_soft` in count bonus so exploration bonus differentiates actions). Default GAR-1 untouched.
- Fixed-layout Maze evaluation that randomizes agent start orientation/position while keeping room/wall grid hash fixed (would give 5 genuinely distinct eval trajectories in fixed layout). Requires wrapper-level decision on `env.reset(seed=...)` + post-reset placement without touching grid — test grid hash explicitly before adoption.


---

## D-024 — One-stream online agent life vs external yardstick splits; mandatory live Pong visualization
- **Date:** 2026-12-28
- **Context:** The researcher clarified the core online-learning principle: when the model plays and learns in Pong, it experiences **one raw stream** of interaction — there is no "training play / validation play" for the model, only online experience learning and frozen testing — and asked to watch live when the model plays Pong. An audit of `P1_EXPERIMENT_PROTOCOL.md` also found H6 had wrongly stated online MFEC encoders fit on offline "Train split" episode files.
- **Decision:**
  1. **Online agent runs (P1.6 and all future closed-loop Pong runs):** zero dataset-split files touch the agent or its encoder. Filter banks initialize only on the first 2,000 lived warm-up steps (shared warm-up per seed for bit-identical experience across arms) and freeze. Testing = `snapshot_for_eval()` frozen copies in `eval_mode=True` on separate fixed-seed workers; the main stream continues undisturbed. Updated H6 protocol accordingly.
  2. **Offline P1.1–P1.5 audits:** episode-disjoint train/val/test splits apply **only to our external ridge yardstick probes** (so our measuring instrument cannot memorize held-out answers). Encoders see only observations and observation history. Pre-registered test count reconciled to 60 Train + 16 Validation + 36 Test = 112 episodes across all sections.
  3. **Live visualization:** every online closed-loop Pong run must ship with a localhost live visualizer showing real observed frames (`OURS` right paddle, `CPU` left paddle), action chosen, side-by-side live learner vs frozen greedy eval, greedy return curves from logged files only, and saved real observation contact sheets for offline replay/inspection.

---

## D-025 — P1.1 held-out result: Sensory Lens fails H1 (`Falsified` on linear and nonlinear probes); stop at Stage 1 gate
- **Date:** 2026-12-28
- **Context:** First milestone experiment after clean-slate reset to Perception. Pre-registered protocol (`docs/research/P1_EXPERIMENT_PROTOCOL.md`), 112 whole-episode Pong dataset (`60` Train / `16` Validation / `36` Test, disjoint seeds `50k/60k/70k`, 3 action policies, 168,348 transitions), separate ground-truth `labels.npz` cross-verified against sprite pixels (`ball_present` 99.04% validation agreement with independent pixel detector). Frozen config (`P1_1_FROZEN_CONFIG.json`, sha `cf0a9e96…`) and lens (`effe24b2…`) committed and pushed to GitHub (`ebcbf4e`) **before** `evaluate-test` loaded any Test row; `evaluate-test` ran once at clean commit `ebcbf4e`.
- **Decision / finding:**
  1. **H1 Falsified** on both `linear` and `rff_512` probes. Size-matched 256-d raw pixels `A_16` beat 256-d Lens `f_tilde` (`B_f`) linear MAEs: `ball_x` 1.95 vs 8.03 px (diff +6.07, CI [+5.74,+6.33]), `our_paddle_y` 3.20 vs 5.79 (+2.60, CI [+2.33,+2.93]), `cpu_paddle_y` 1.71 vs 3.95 (+2.25, CI [+2.16,+2.34]), while `ball_y` non-inferior (+0.96, CI [+0.87,+1.04]). Mean position MAE 2.02 vs 4.99 px. Nonlinear H=512 also fails size-matched non-inferiority (`B_f` mean MAE 5.31 vs `A_16` 2.77 px).
  2. Validation-only adjustments made before freeze (all documented in protocol, zero Test contact): exact `basis_mean` centering for RFF ridge intercept; extension of `lambda_rel` grid downward to `{1e-4, 1e-3, ...}` after 30/30 validation boundary hits at `0.01`.
  3. **Stopped at P1 Stage 1 gate** per milestone-by-milestone agreement. GAR-1 `gar/` and Phase C kill rules untouched. Stage 2 (P1.2) requires researcher approval and recommended clarification: test spatial organization at finer grids computed from unpooled `15×15` filter response maps (since re-pooling an already `4×4`-pooled `f_tilde` cannot recover lost sub-cell resolution).
- **Artifacts:** `docs/research/P1_RESULTS.md`, `docs/research/P1_1_FROZEN_CONFIG.json`, `docs/research/figures/p1_1_*.png`, `docs/research/tables/p1_1_*.csv`.

---

## D-026 — P1.2 held-out result: H2 `Null` at matched 256-d; finer spatial bins help linear decoding, cosine k-NN reveals sub-pixel ball geometry; stop at Stage 2 gate
- **Date:** 2026-12-28
- **Context:** Researcher approved proceeding with Option A (P1.2 Spatial Organization and Pooling). Protocol pre-declared exact `C_2x2` (64-d), `C_4x4_disjoint` (256-d non-overlapping), `C_8x8` (1024-d) features from unpooled 15×15 filter responses on the identical frozen filter bank (`lens_sha256 = effe24b2…`), H2 operational Boolean rules, and secondary `knn_cos` (non-backprop cosine k-NN) probe. Frozen config (`P1_2_FROZEN_CONFIG.json`, sha `04d67c2e…`) committed in `b480ddd` and pushed to `origin main` before any C variant touched Test. Push-sync, clean-tree, and SHA-256 gates enforced in code.
- **Decision / findings:**
  1. **Pre-registered H2 = `Null`** (`C_4x4_disjoint` vs `B_f` labeled `Not supported` on both linear and RFF-512 probes): non-overlapping 4×4 bins do not beat stock overlapping 4×4 (`ball_x` linear `8.72` vs `8.03` px, paired diff `+0.69` px `[+0.63, +0.75]`). Partition overlap at 4×4 is not the bottleneck.
  2. **Spatial resolution matters for linear readout:** `C_8x8` (1024-d) cuts linear `ball_x` MAE from `8.03` to `3.70` px (paired `−4.33` px) and `our_paddle_y` from `5.80` to `1.58` px (beating `A_32` raw pixels `1.74` px), though `A_32` still wins linear `ball_x` (`1.38` vs `3.70` px).
  3. **Ball position is present in a locally clustered nonlinear manifold in lens space:** cosine k-NN (`k=10`, selected on Validation for all methods) on `B_f` achieves `ball_x` `1.335` px (`R²=0.926`) vs `8.03` linear, and on `C_8x8` achieves **sub-pixel `ball_x` `0.422` px (`R²=0.974`) and `ball_y` `0.147` px (`R²=0.999`)** on held-out Test, while raw-pixel k-NN gets `5.92–7.40` px on `ball_x`. Paddle height is read better linearly. This explains why MFEC's neighborhood-retrieval reading succeeds on lens keys while GAR-1's linear Rule Book struggles.
  4. **Transparency:** P1.1 baselines reproduced on Test with `0.0` MAE drift. A post-test JSON serialization omission (`paired_comparisons` key not written to file) was fixed in `78effd9`; run-1 output preserved and run-2 method metrics verified bit-identical (`0.0` max difference).
  5. **Stopped at Stage 2 gate.** Recommended next: P1.3 (Temporal information, H3) with pre-registered Validation-selected base representation among `{A_16, B_f, C_8x8}` and an added non-backprop local/kernel velocity probe alongside linear and RFF probes (since random-ReLU probes proved weak on high-dim sensory features).
- **Artifacts:** `docs/research/P1_RESULTS.md` (Part II), `docs/research/P1_2_FROZEN_CONFIG.json`, `docs/research/tables/p1_2_test_results.json`, `docs/research/tables/P1_2_TABLES.md`, `docs/research/figures/p1_2_*.png`.
