# GAR — General Agent Reasoning

Research environment for investigating **GAR-1**, a given non-backpropagating, closed-form architecture (episodic memory + RLS/LSTD prediction + surprise/event controller), on online raw-pixel streams.

This repository is a **scientific research environment**, not a general-purpose RL library. GAR-1's default equations and mechanisms are fixed by the researcher; module changes happen only through pre-declared ablation switches or separately named frozen configs.

## Architecture overview

```mermaid
flowchart LR
  P["64x64x3 uint8 RGB<br/>+ scalar reward + term/trunc"] --> L["1. Sensory Lens<br/>gray + 8x8 patches<br/>frozen PCA / generalized-eigen filters"]
  L --> S["2. Scrapbook<br/><=20,000 preallocated notes<br/>k-NN + 1-step Bellman backups<br/>merge + LRU dedup"]
  L --> R["3. Rule Book<br/>per-action RLS transition/reward<br/>recursive LSTD(0) state value"]
  L --> E["4. Surprise Referee<br/>pre-update error + confidence gate<br/>Steady / Surprise / Tidy-Up"]
  S --> A["5. Action Reasoning<br/>trust-blended Q, optional CEM<br/>eps + count exploration"]
  R --> A
  E --> R
  E --> S
  A -->|action| W["Isolated env worker process"]
```

## Non-negotiable rules

- **No backpropagation or learned encoders:** no gradients, optimizers, `nn.Parameter`, pre-trained weights, or game-specific heuristics inside `gar/` or baselines.
- **Strict sensory firewall:** agents receive only `rgb` (uint8 `64×64×3`), scalar `reward`, `terminated`, `truncated`. Never `info`, RAM, coordinates, switch times, or layout IDs.
- **Bounded memory:** Scrapbook ≤ 20,000 notes in fixed `data_ptr()` tensors; fixed-size Rule Book matrices; raw warm-up frames deleted immediately after lens freeze.
- **Guess before learn; pure evaluation:** step-*t* surprise and predictions use pre-update state; greedy evaluation runs on an isolated deep-copied snapshot in separate eval workers.
- **Fair comparisons & honest reporting:** identical post-warm-up raw-frame budgets, shared bit-identical lens per `(env, seed)`, validation seeds for tuning only, failed runs archived/marked invalid (never silently overwritten).

## Repository layout

```text
configs/                 # gar1_default.yaml, frozen configs, per-arm override YAMLs
gar/core/                # environment-agnostic GAR-1 implementation (pure tensors, @torch.no_grad)
environments/            # worker_protocol.py (server), worker_client.py, wrappers, game workers
baselines/               # MFEC, CleanKNN_HC, Random, RunRightPrior variants
experiments/             # run_train.py, run_matrix.py, calibrate.py, dashboard.py, smoke & plot scripts
tests/                   # unit, firewall, eval-purity, and subprocess worker tests
scripts/                 # setup_environments.sh / .ps1 (Linux/WSL bash and Windows PowerShell)
docs/                    # ALL documentation, decisions, protocols, and experiment results
  architecture.md        # exact GAR-1 equations, shapes, defaults, switches (synced with gar/core)
  decisions.md           # decision log (context -> decision -> rationale -> evidence)
  protocols/             # pre-registered protocols (v1 ...); never edited silently after data
  experiments/           # experiment index + one self-contained folder per phase (report, plots, CSVs)
  templates/             # report template for future phase gates
results/                 # git-ignored raw runs, checkpoints, logs, shared warm-ups
```

## Documentation and results entry points

| Document | Contents |
|---|---|
| [docs/README.md](docs/README.md) | Documentation map and conventions |
| [docs/architecture.md](docs/architecture.md) | Exact math, tensor shapes, defaults, and switch meanings |
| [docs/decisions.md](docs/decisions.md) | Engineering & experimental decisions with rationale and evidence |
| [docs/protocols/protocol_gar1_pixels_v1.md](docs/protocols/protocol_gar1_pixels_v1.md) | Pre-registered hypotheses H1–H5, budgets, baselines, kill rules |
| [docs/experiments/README.md](docs/experiments/README.md) | Experiment registry and links to phase results |
| [docs/experiments/phase-a/report.md](docs/experiments/phase-a/report.md) | **Latest report — Phase A** |

## Environments and quickstart

Three isolated interpreters are configured by setup scripts and recorded in local, git-ignored `env_paths.json`:

- **Agent** (`.venv` or existing working CUDA PyTorch cu128+): PyTorch, NumPy, PyYAML, pytest, matplotlib, psutil, Pillow — never imports `gymnasium`.
- **Pong + Maze** (`.venv-gym`): `gymnasium>=1.0`, `ale-py>=0.9` (bundled ROMs), `minigrid`, Pillow.
- **Mario** (`.venv-mario`, Python 3.13): `gym-super-mario-bros==9.1.0`, `nes-py==9.0.1` installed with binary wheels only.

```bash
# Setup (on WSL with repo on a slow 9p mount, GAR_VENV_HOME=/root/gar_venvs keeps venvs on native ext4)
bash scripts/setup_environments.sh              # Linux/WSL
# powershell scripts/setup_environments.ps1      # Windows

# Full unit, firewall, purity, and worker tests (including Mario)
.venv/bin/python -m pytest tests/ -v --tb=short
# Faster non-Mario subset:
.venv/bin/python -m pytest tests/ -q -m "not mario"

# Live dashboard from logged files only (auto-refreshes every 30s when opened)
.venv/bin/python -m experiments.dashboard --out results/dashboard.html
```

Never push to GitHub or alter remotes without explicit researcher instruction.
