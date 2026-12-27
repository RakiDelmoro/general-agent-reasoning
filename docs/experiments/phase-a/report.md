# Phase A Report — GAR-1 Research Environment Charter, Scaffold, Workers, Tests, and Smoke Benchmarks

**Gate status: PASSED — STOPPED at Phase A gate. Phase B has not been started.**
No learning experiments on test seeds, no Phase B calibration, and no Pong A → B → A hypothesis tests have been run. All runs below are unit/integration tests or fixed-config Phase A smoke runs on seed `0`.

## 1. Provenance, repository root, and commits

- Repository root (`pwd` and `git rev-parse --show-toplevel`): `/workspaces/general-agent-reasoning` (this is the root of the GAR repository; no nested `GAR/` or `general-agent-reasoning/` project directory was created). Existing git remote `origin` was left untouched and **nothing was pushed**.
- Pre-registration & charter commit (written and committed before any agent code or learning run): `c0d791f44cd4e56c0babd18bf10fe3ad393eb0e1` (`phase-a: pre-register protocol and GAR-1 research charter`). Contained `README.md`, `ARCHITECTURE.md`, `protocol_gar1_pixels_v1.md`, `configs/gar1_default.yaml`, `.gitignore`, `requirements-agent.txt`, and setup scripts (documents were subsequently relocated into `docs/`; see `docs/decisions.md` D-016).
- Phase A implementation & tests commit: `c67e4aaf77679e4a6d8258d00a1dc8b368807656` (`phase-a: core GAR-1 + workers + passing unit tests`).
- Original Phase A report commit: `0639b881d1572c6eb7730b394aa267b87198e8f3` (`phase-a: add Phase A gate report and smoke evidence`). The report and its two tracked artifacts were then moved into this self-contained folder `docs/experiments/phase-a/` (`report.md`, `smoke.png`, `smoke_summary.csv`) without altering any numbers.
- Provenance note on `run_meta.json` inside smoke folders: smoke benchmarks were executed on the working tree immediately preceding commit `c67e4aaf...`, so `run_meta.json` records `git_commit = c0d791f...` and `git_dirty_at_start = true`. After committing `c67e4aaf`, only reporting/checkpoint-filename cleanups (`memory_size_final` reporting for non-GAR baselines, suppressing duplicate `ckpt_last.pt`, and a dashboard subplot index fix) and documentation were added — **zero learning math, lens math, worker math, or policy math changed after the final 27-test and smoke runs**. Superseded debugging smoke runs were **moved (never deleted)** to `results/archive_phase_a_iterations/` with `ARCHIVE_NOTE.txt` and their original `FAILED.txt` files preserved.
- Default config SHA-256 (`configs/gar1_default.yaml`): `23604ceee1fc50f2144637352cd58aea4faa07927c6d1b11689ab49838694a36`. `configs/gar1_v1_frozen.yaml` is intentionally **not** created yet (Phase B deliverable).

## 2. Hardware and Python environments

Hardware verified: WSL2 Linux (`6.18.58.1-microsoft-standard-WSL2`), NVIDIA GeForce RTX 5050 Laptop GPU (total VRAM 8123.4 MiB, 20 SMs), ~15 GB RAM visible to container. PyTorch CUDA compute capability `(12, 0)` (sm_120 Blackwell).

| Environment | Interpreter (in `env_paths.json`) | Python | Key packages / verification |
|---|---|---|---|
| Agent | `/workspaces/general-agent-reasoning/.venv/bin/python` | 3.12.16 | `torch 2.11.0+cu128` (`torch.version.cuda = 12.8`), `torch.cuda.is_available() == True`, `get_device_capability() = (12, 0)`; 1024×1024 CUDA matmul smoke passed; `numpy`, `pyyaml`, `pytest 9.2.0`, `matplotlib`, `psutil`, `pillow`. Zero gym packages imported in agent process. |
| Pong + Maze | `/workspaces/general-agent-reasoning/.venv-gym/bin/python` | 3.12.16 | `gymnasium 1.4.0`, `ale-py 0.12.1` (bundled ROM loaded), `minigrid 3.3.0`, `numpy`, `pillow`. |
| Mario | `/workspaces/general-agent-reasoning/.venv-mario/bin/python` | 3.13.18 | `gym-super-mario-bros 9.1.0`, `nes-py 9.0.1` installed with `--only-binary :all:` (**binary wheels only — zero C++ source build**), `numpy 2.5.5`, `pillow`. Headless `obs` from reset/step is `(240, 256, 3)` `uint8` and `env.render()` also works `(240, 256, 3)`; pixel source configured to native `obs`. Action encoder: `JoypadSpace` verified (`_button_map` string lists, action 0 bitmask `0`, 6 button bitmasks `[0, 128, 129, 1, 130, 131]`). |

`env_paths.json` sets `mario_status: "READY"` (`mario_python` non-null). It is git-ignored as required.

**WSL 9p storage note:** this container's working directory is a 9p mount backed by Windows `C:\`, where hardlinks fail and copying PyTorch CUDA wheels (several GB) stalled for >12 minutes. The three virtualenvs were therefore installed on native Linux filesystem (`/root/gar_venvs/...`) using uv hardlinks (installed in ~25 seconds once cached) and symlinked at repo-root `.venv`, `.venv-gym`, `.venv-mario` so all standard `.venv/bin/python` and `env_paths.json` paths work unchanged. `.gitignore` explicitly ignores both directory and symlink forms of `.venv*`. `scripts/setup_environments.sh` supports `GAR_VENV_HOME=/native/path` to reproduce this on WSL mounts and defaults to normal in-repo `.venv` directories on native NTFS/ext4.

## 3. Test results (verbatim counts)

Final clean full suite command (run after all learning/worker/memory optimizations, before report-only edits):

```bash
.venv/bin/python -m pytest tests/ -v --tb=short
```

Verbatim pytest summary:

```text
collected 27 items
...
======================== 27 passed in 227.05s (0:03:47) ========================
```

- **27 passed, 0 failed, 0 skipped.** Full Mario worker tests were included (not deselected). For `-m "not mario"`, the Mario-specific tests are marked `@pytest.mark.mario` so the fast subset also runs cleanly, but we ran and report the complete unfiltered suite.
- Breakdown: 3 baseline/config/switch/greedy-eval tests + 9 environment worker tests (Pong determinism/payload/close, Maze determinism/payload/layouts/close, Mario determinism/payload/close) + 1 eval-purity & `weights_only` round-trip test + 3 firewall/signature/spy tests + 1 LSTD small-MDP test + 4 memory integrity tests + 1 no-backprop/50k-bound test + 3 referee FSM/pre-update tests + 1 exact RLS test = **27 tests**.
- Worker determinism passed for all three games over 40 actions from fresh processes (`seed=123`; Maze fixed layout seed `12345`): identical RGB SHA-256 sequences and rewards, zero emulator non-determinism observed. Clean close killed child PIDs (checked via `psutil.pid_exists`) with idempotent `.close()`. A system-wide `psutil` scan for `environments.worker_protocol` processes after smoke and after resume returned `[]` (zero leftover child PIDs).

## 4. Smoke benchmark setup and invariants

Each smoke run used `configs/gar1_default.yaml` (planning OFF), a 2,000-transition shared random-policy warm-up file generated from scorer `PCG64(seed+300000)` and saved to `results/shared_warmup/<env>_seed0.npz` (Mario and Maze files also cached there), `run_shared_warmup(records)` replayed before touching live training env, followed by **5,000 post-warm-up live decisions**, then 5 greedy evaluation episodes on separate persistent eval workers with fixed seeds `[7000..7004]`. Smoke budgets are decision-bounded (`--budget-decisions 5000`); exact achieved post-warm-up raw frames are logged per run. Timing `train_wall_s_excluding_eval` is the sum of live decision intervals (`agent.act` + worker step RPC + `agent.observe`, including learning and Quiet Tidy-Up, excluding episode resets, file logging, greedy evaluation, and lens warm-up/replay).

Verified invariants on all runs:

- Lens frozen after 2,000 transitions and hash **unchanged** from freeze to run end (`lens_unchanged_since_freeze = True` for 4/4 runs).
- **Pong GAR1 and Pong MFEC lens SHA-256 identical**: `b35f546533b33600c8b4380de033d02fe7da5af0ccb81885a73929249b038586` (both from shared warm-up file SHA-256 `9020bc19dfb0af494e95f001d486301ca1cab43eaba403497a81b5d7e158852c`). `experiments.run_matrix.verify_lens_hashes(results, 'pong', 0)` also passed. In a separate probe, GAR1 and MFEC `k_t` lookup keys on identical observations and trace states were **bit-identical** (`max abs diff = 0.0` on steps 0 and 1).
- `memory.size <= 20,000` (max observed 6,779) and all preallocated `data_ptr()` values fixed (enforced in unit tests too). Preallocated tensors copied via `load_state_dict` preserve `data_ptr()`.
- Visit accounting: `sum(n[:size]) + evicted_visits <= total_writes` held on all GAR1 smoke runs after consolidation (exact equality holds before cross-note `consolidate_merge`; unit test verifies exact `== 50,000` across 50,000 writes with LRU eviction, and exact `sum(n)` conservation across `consolidate_merge`). Live `consolidate_merge` inside Quiet Tidy-Up executed 4 times on Pong GAR1 and 1 time on Mario GAR1 without pointer changes or non-finite values.
- Every smoke checkpoint (`ckpt_<actual_raw>.pt` and `last.ckpt.pt`) loaded successfully with `torch.load(..., weights_only=True)` (`ckpt_weights_only_load_ok = True` for 4/4). Note smoke folders still contain an extra `ckpt_last.pt` produced by the pre-cleanup `save_checkpoint('last')` call; current code writes only `ckpt_<budget>.pt` and `last.ckpt.pt`.
- Resume smoke check (archived non-deleted in `results/archive_phase_a_iterations/phaseA_resume_check`): ran 100 post-warm-up decisions on Pong GAR1, then `experiments.run_train --resume <dir> --budget-decisions 200 --eval-episodes 1` restored agent/RNG/runner state from `last.ckpt.pt` (`weights_only=True`), continued to 200 decisions, and exited `status: completed`. Live emulator internal state is not serialized (documented resume semantics).

## 5. Smoke throughput, VRAM, memory, and referee table

| Env | Arm | Post-warm-up decisions | Post-warm-up raw frames | Timed decision-loop wall (s) | Live dec/s | Raw frames/s | Peak torch alloc VRAM (MiB) | Final memory size | Surprise time % | Surprise openings | Chapters | Tidy count | Tidy total ms | Tidy % of timed loop wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pong | GAR1 (default) | 5,000 | 19,998 | 61.294 | **81.57** | **326.26** | 402.66 | 6,456 | 10.84% | 10 | 0 | 4 | 2,756.10 | 4.50% |
| Pong | MFEC | 5,000 | 19,994 | 38.935 | 128.42 | 513.53 | 266.76 | 5,735 | — | — | — | 0 | 0 | — |
| Maze (fixed, skip 1) | GAR1 (default) | 5,000 | 5,000 | 71.693 | 69.74 | 69.74 | 559.01 | 619 | 1.02% | 3 | 0 | 0 | 0 | 0% |
| Mario (skip 4) | GAR1 (default) | 5,000 | 19,972 | 86.335 | 57.91 | 231.33 | 544.51 | 6,779 | 8.26% | 16 | 0 | 1 | 669.71 | 0.78% |

- **Pong throughput target:** target was **≥ 80 live decisions/sec on Pong without planning**. GAR-1 default achieved **81.57 dec/s (326.26 raw frames/s)** *including* online RLS/LSTD/Scrapbook learning and 4 Quiet Tidy-Up cycles (2.756 s total tidy wall inside the timed loop). With consolidation switched off it is faster still; we report the stricter default-config number. Initial pre-optimization smoke measured 78.24 dec/s; profile-driven optimizations described in §7 raised it above 80 while passing all 27 tests.
- Maze (69.74 dec/s) and Mario (57.91 dec/s) are reported as measured; the brief's ≥80 target is specified for Pong without planning.
- Peak VRAM column is `torch.cuda.max_memory_allocated()` (tensor allocation peak, not CUDA context reserved pool). All GAR-1 smoke runs used < 560 MiB of tensor memory — far below the 8 GB budget.
- `chapter_tags` were 0 on default config because `referee.use_chapter_tags` defaults to `False` (chapter module off by default per pre-registered config).
- Throughput / referee numbers on Maze and Mario (and smoke returns below) are hardware and harness diagnostics only, **not** hypothesis evaluations. Note on Surprise time % on default Pong (10.84% over 5,000 live decisions): this is an untuned default-threshold smoke number — Phase B explicitly measures stationary validation false-Surprise rates and calibrates thresholds to < 2% stationary Surprise time on validation seeds before Phase C.

Lens SHA-256 per smoke environment (seed 0):
- Pong (`GAR1` and `MFEC`): `b35f546533b33600c8b4380de033d02fe7da5af0ccb81885a73929249b038586`
- Maze (`GAR1`): `23a95b19fa19b02f9044909ef6d6fad65b82ef13cd609a79dd2cd5f39293bda2`
- Mario (`GAR1`): `7ddd3475493aa6863085154bb49ba92ee5ffc3e0bc7420338cd4f19d91a3e4f9`

## 6. Smoke greedy evaluation (NOT Phase C/D/E results)

Settings: single seed `0`, end of 5,000 post-warm-up decisions (~20k raw frames on Pong/Mario, 5k steps on Maze), 5 greedy episodes on separate persistent eval workers at seeds `[7000..7004]`, `eps=0`, count bonus 0, zero learning/memory writes, traces reset per episode, saving real observed PNG thumbnails to `<run_dir>/frames/` (used by `experiments/dashboard.py` under label "observed frames").

| Env / Arm | Per-episode greedy returns | Mean | Scorer metrics |
|---|---|---|---|
| Pong GAR1 default | `[-21, -21, -21, -21, -21]` | -21.0 | 0/21 points scored in all 5 episodes |
| Pong MFEC | `[-18, -18, -20, -20, -16]` | -18.4 | 4-point difference vs default smoke GAR1 |
| Maze GAR1 default (fixed layout) | `[0.946, 0.946, 0.946, 0.946, 0.946]` | 0.946 | `goal_reached = True` on 5/5 episodes, all 6 decisions long |
| Mario GAR1 default (`mario_reward="env"`) | `[786.0, 786.0, 786.0, 786.0, 786.0]` | 786.0 | Native reward is **dense-shaped progress + events (clipped per raw step)**. Scorer game metrics: `score` mean **100.0**, `progress_max` mean **898.0** (`x_pos`), `flag_get` **0/5**, death **5/5** at 292 decisions (~1,168 raw frames) each |

Maze goal reward check: a scorer-only BFS path-finder probe (used once in setup diagnostics, never given to any agent) reached the goal at `step_count = 6` on layout seed `12345` and observed `reward = 0.946` (`1 - 0.9 * 6 / 100`), `terminated = True`, `truncated = False`, confirming MiniGrid's positive goal reward convention and our scorer `goal_reached = terminated and reward > 0` formula.

![Phase A smoke logged curves](smoke.png)

Small tracked CSV table: [`smoke_summary.csv`](smoke_summary.csv) (~0.9 KB, stored beside this report). Live dashboard verified to render from real files only into `results/dashboard.html` (`python -m experiments.dashboard --out results/dashboard.html`).

## 7. Bugs found & fixes during Phase A (all fixed before final verification)

1. **Cross-version multiprocessing spawn ABI failure (Python 3.12 parent → Python 3.13 Mario child):** `multiprocessing.spawn` overwrites child `sys.path` with the parent's stdlib paths before unpickling target, causing `ModuleNotFoundError: No module named '_random'` (3.12 stdlib imported inside 3.13). **Fix:** replaced transport with `subprocess.Popen` running each venv's own interpreter (`start_new_session=True`, `PYTHONPATH` set only to repo root, `PYTHONHOME` removed) plus **localhost TCP length-prefixed pickle frames** with socket timeouts, startup handshake, traceback forwarding, log capture, and process-group cleanup. This is one of the explicitly allowed transports in the brief. All 9 worker tests (incl. 3 Mario tests) then passed.
2. **Pong ALE action names do not contain `'UP'`/`'DOWN'`:** `ale-py` 0.12 `ALE/Pong-v5` `get_action_meanings()` returns `['NOOP', 'FIRE', 'RIGHT', 'LEFT', ...]`. Pixel-difference probe on player paddle columns showed full ALE action 2 (`RIGHT`) moves paddle **UP** (y 34..111) and action 3 (`LEFT`) moves paddle **DOWN** (y 96..193). **Fix:** documented deterministic fallback (`UP→RIGHT` index 2, `DOWN→LEFT` index 3) so reduced actions remain `['NOOP','FIRE','UP','DOWN']` mapped to full indices `[0,1,2,3]`; A → B → A swap is reduced indices `(2,3)` and full `(2,3)` simultaneously. Recorded in protocol pre-experiment clarifications.
3. **MiniGrid 3.3 API and fixed-layout trap:** `env.unwrapped.actions` is an `IntEnum` (`left=0, right=1, forward=2`), and `env.reset()` with no seed generates a **new** FourRooms layout (3 differing grid hashes observed). **Fix:** map by enum key `.value`; fixed mode calls `env.reset(seed=12345)` on **every** reset (verified bit-identical grid hash across episodes); random mode draws from scorer `PCG64(seed+200000)`. `MiniGrid-FourRooms-v0` default `max_steps` measured to be **100** (`truncated=True` at time limit).
4. **`torch.linalg.eigh(A, B)` does not accept a generalized matrix `B`** (second positional argument is `UPLO: str`): replaced with exact Cholesky-whitened generalized symmetric eigenproblem in pure torch (`L = cholesky(B)`, `C = L^-1 A L^-T` symmetrized, `eigh(C)`, `V = L^-T W`, unit column norms, descending eigenvalues), documented in `docs/architecture.md`. Verified in all warm-up freezes including tests.
5. **Core firewall tokens in `gar/core/`:** env-name helper in `gar/core/config.py` contained game names, and local variable `max_pos` contained banned substring `x_pos`. **Fix:** moved `resolve_env_defaults` to `experiments/run_train.py` (runner-side, where env names belong) and renamed variable to `peak_idx`. Firewall test now scans all 9 `gar/core/*.py` files clean.
6. **Missing `snap.observe` in greedy evaluation harness:** first smoke attempt failed immediately at the second greedy `act` on a snapshot because `run_greedy_eval` stepped the env without calling `snap.observe`. Fixed and added regression test `test_run_greedy_eval_calls_observe_between_acts` (also asserts saved observed PNGs and clean PID exit). Failed folder retained under archive with `FAILED.txt`.
7. **Repeated `NpzFile[key]` decompression OOM:** `load_or_generate_shared_warmup` indexed `data['next_rgb'][i]` inside a 2,000-item list comprehension; each `NpzFile[key]` access re-decompresses the whole array from the zip (2000 × ~25 MB reads → `OSError: Errno 12 Cannot allocate memory`). **Fix:** load each array once inside `with np.load(path) as npz:` and slice memory; warm-up file now loads in ~0.48 s.
8. **Throughput below 80 dec/s initially (78.24 dec/s on Pong GAR1):** profiling found per-action `torch.nonzero` loops (each triggers CUDA sync), multiple scalar `.item()` syncs per `learn_transition`, and large `[4096, 4, size]` unchunked KNN tensors during Quiet Tidy-Up. **Fix (math-preserving only):**
   - Vectorized per-action masked top-k (`+inf` mask for other actions, `w=0` on padded entries) over one topk; verified against per-action loop with `max diff = 0.0` (both `q_mem` and `std_q`) and exact `covered` mask equality.
   - L2-cache-friendly chunking of query rows (`2e6 // size` rows per chunk) — value-exact across chunk boundaries (`diff = 0.0` for B=300 test crossing chunks).
   - Reduced scalar syncs in `learn_transition` by using GPU running-mean updates on `n_old` tensor and pre-update neighbor `scout_transition` fused with referee telemetry into **one** GPU→CPU `.tolist()` transfer per learning step. Verified `W` and `Q` max diff `0.0` over 400 steps vs un-scouted path and re-ran `test_memory_integrity.py` + `test_no_backprop.py` + `test_eval_purity.py` in the full 27-test suite.
9. **Baseline trace advance double-counting risk & key drift:** MFEC and CleanKNN were advancing tracker traces with `tracker.encode(next_frame)["hf_t"]` (trace through *next* frame) and unquantized RGB gray live vs quantized warm-up gray. Fixed both to advance with current step's `hf_t` and `lens.f_tilde(next_gray_u8)` and removed redundant re-normalization of already unit-norm keys. Result: GAR1 and MFEC `k_t` verified bit-identical (`0.0` diff) on identical observations and traces.
10. **Dashboard subplot indexing and duplicate `ckpt_last.pt`:** fixed `axes.flat[plotted:]` indexing on 2D `subplots(..., squeeze=False)` grid and re-rendered `results/dashboard.html` from logged files only. Stopped emitting redundant `ckpt_last.pt` alongside `last.ckpt.pt`.

## 8. Negative & Null Results

- **Default untuned GAR-1 smoke return on Pong is poor at 20k post-warm-up raw frames:** greedy return `-21.0` on every one of the 5 smoke eval episodes (conceded all 21 points without scoring), vs `-18.4` mean for MFEC on the exact same frozen lens keys. This is **not** a Phase C H1 result (Phase C uses validation-frozen thresholds, budgets 25k–250k raw frames, and test seeds `[0,1,2]`), and Phase B has not yet been run. It is reported plainly as a smoke observation and a reason Phase B calibration matters.
- **Stationary Surprise time in default smoke was 10.84% on Pong and 8.26% on Mario** (over only 5,000 post-warm-up decisions after a 2,000-step random warm-up; Maze fixed layout was 1.02%). Phase B's explicit rule requires low stationary Surprise fraction (< 2% on validation streams) before choosing `open_thresh`/`close_thresh`; default 2.5/1.4 thresholds are not assumed calibrated.
- **Greedy smoke trajectories repeat across the 5 eval episodes in deterministic environments:** on Pong GAR1 and Mario GAR1 all 5 greedy episodes produced identical returns (Pong `-21` ×5; Mario `786.0` shaped / `score=100` ×5, `progress_max=898` ×5). With deterministic emulation and a deterministic greedy policy, only environment seed variation (level layout/spawn randomization, which for Mario 1-1 and fixed Maze is zero) creates cross-seed variation. MFEC's random tie-break among tied uncovered/zero-value actions (via its seeded `tie_rng` advancing across episodes on the shared snapshot) produced its variation across eval episodes.

## 9. Limitations and documented implementation notes

- **Fixed-layout Maze resets also fix agent spawn:** because MiniGrid takes one seed for layout + agent start and fixed mode passes `fixed_layout_seed=12345` on every reset (required to keep `grid.encode()` hash constant), `reset(seed=7000..7004)` in fixed mode produces identical initial states on all 5 eval workers. Phase D should note that fixed-layout greedy evaluation on one fixed layout measures a single start state unless a separate spawn-randomization option (preserving layout grid) is explicitly approved.
- **Resume semantics:** `--resume` restores agent tensors, `data_ptr`-preserving preallocated memory, referee state, short-term traces, RNG generator states, cumulative frame/decision counters, switch state, and `completed_evals`. It does not serialize emulator internal state (ALE state or NES CPU/PPU RAM); on resume it starts a fresh live episode at a deterministic derived seed and resets short-term traces (`agent.end_episode()`). Documented in `docs/protocols/protocol_gar1_pixels_v1.md` and `run_meta.json`.
- **Pre-existing spec quirks documented, not silently redesigned:**
  - Brief's tidy code snippet indexed `q_blend_batch(...)[1]` (`beta`) before `.max(dim=1)`; implemented `q_blend_batch(...)[0].max(dim=1)` selecting `q_blend` values as specified in prose and warm-up replay.
  - Brief's count-bonus formula `eta / sqrt(N_soft + 1.0)` adds one scalar `N_soft` (not per-action) to `scores`, which is invariant under `argmax`. Implemented exactly as given (`count_bonus_eta` default 0.05 has no effect on non-planning argmax; randomized tie-break is not added to GAR-1 default) and noted in `docs/architecture.md`.
  - Memory `total_writes` remains cumulative historical `learn_transition` calls; after cross-note `consolidate_merge`, `sum(n[:size]) + evicted_visits <= total_writes` with exact `sum(n)` and `evicted_visits` conservation by merge/eviction rules (documented in `docs/architecture.md`).
- **Storage and portability:** on a normal Windows 11 NTFS machine `scripts/setup_environments.ps1` creates regular in-repo `.venv` folders. Our container used native-ext4 venvs behind repo-root symlinks; those symlinks and `results/` (including all 133 MB checkpoints, warm-up `.npz` files, and dashboard HTML) are git-ignored and were never committed. Pre-existing untracked `.devcontainer/devcontainer.json` was left untouched and untracked.

## 10. Exact commands to reproduce

From `/workspaces/general-agent-reasoning`:

```bash
# 1. Environment setup (already run; env_paths.json present and Mario READY)
# On WSL with repo on 9p, use native filesystem for speed: GAR_VENV_HOME=/root/gar_venvs bash scripts/setup_environments.sh
bash scripts/setup_environments.sh

# 2. CUDA capability check (or run inside python)
.venv/bin/python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_capability(0))"

# 3. Full test suite (27 tests incl. Mario; use -m 'not mario' for non-Mario subset)
.venv/bin/python -m pytest tests/ -v --tb=short
# Faster subset excluding Mario:
.venv/bin/python -m pytest tests/ -q -m "not mario"

# 4. Phase A smoke benchmarks (Pong GAR1, Pong MFEC, Maze GAR1, Mario GAR1 when venv ready)
.venv/bin/python -u -m experiments.smoke_phase_a

# 5. Rebuild plots/tables and dashboard from logged CSV/JSONL files only
.venv/bin/python -m experiments.plot_phase_a
.venv/bin/python -m experiments.dashboard --out results/dashboard.html

# 6. Example single-arm runner call (Phase C-style budget flags supported; NOT run here for 25k+ budgets)
.venv/bin/python -m experiments.run_train --env pong --arm GAR1 --schedule stationary --seed 0 --budget 25000
```

## 11. Next step (requires explicit researcher approval)

Phase A gate is complete and we are stopping here per the brief (`AUTO_PROCEED_PHASES` was not set). Next on approval is **Phase B**: validation-only calibration on Pong seeds `[101, 102, 103]` (`experiments/calibrate.py` present; uses only validation seeds, pre-declares an ≤8-cell grid around measured `s_fast` and `d1` quantiles including default `2.5/1.4`, enforces <2% stationary Surprise criterion, and writes SHA-256-hashed `configs/gar1_v1_frozen.yaml`).
