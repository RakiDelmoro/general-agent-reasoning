# GAR — General Agent Reasoning Research Environment

This repository is a **dedicated scientific research environment** for one given research goal and one given architecture: **GAR-1**. It is not a general-purpose RL library or a demo collection.

## Research goal

Investigate whether an agent built strictly from non-backpropagating, closed-form mechanisms — fast episodic memory plus recursive least-squares prediction, modulated by a surprise/event controller — can:

1. learn online from raw visual streams (64×64 RGB pixels and scalar reward only, batch size 1, random initialization, no raw-experience replay after lens warm-up);
2. be sample-efficient at small-to-moderate frame budgets relative to MFEC and simple/null baselines;
3. adapt quickly to hidden A → B → A dynamics changes without catastrophic forgetting;
4. distinguish true surprise ("confident and wrong — rules may have changed") from mere novelty ("never seen this — explore normally"), and consolidate memory during quiet periods without spending environment frames;
5. identify honestly which modules causally contribute, through on/off ablations and fair baselines with no hidden helpers.

## Given architecture: GAR-1

GAR-1 is fixed by the researcher. Its equations, memory rules, surprise formula, confidence/trust blending, and action rule are not redesigned silently. Experimental variants must live behind explicit off-by-default switches or separately named variant YAMLs and be reported as proposals.

```mermaid
flowchart LR
  P["64x64x3 uint8 RGB + scalar reward + term/trunc"] --> L["1. Sensory Lens<br/>gray + 8x8 patches -> frozen PCA/GED filters<br/>z_t and unit key k_t"]
  L --> S["2. Scrapbook<br/><=20,000 preallocated notes<br/>k-NN + 1-step Bellman backups<br/>merge + LRU + dedup"]
  L --> R["3. Rule Book<br/>per-action RLS transition/reward model<br/>recursive LSTD(0) state value"]
  L --> E["4. Surprise Referee<br/>pre-update error + confidence gate<br/>Steady / Surprise / Chapter tags / Tidy-Up"]
  S --> A["5. Action Reasoning<br/>trust-blended Q, optional CEM rollouts<br/>eps + soft count exploration"]
  R --> A
  E --> R
  E --> S
  A -->|action| ENV["Worker subprocess env"]
```

## Non-negotiable rules

- **No backpropagation anywhere in the agent:** no `.backward()`, autograd, optimizers, `nn.Parameter`, or `requires_grad=True`. No pre-trained weights or learned encoders.
- **Strict sensory firewall:** agents receive only `rgb` (uint8, 64×64×3), scalar `reward`, `terminated`, and `truncated`. Never `info`, RAM, coordinates, switch times, layout IDs, or episode numbers.
- **Bounded, preallocated memory:** Scrapbook ≤ 20,000 notes; Rule Book matrices are fixed size; raw warm-up records are deleted immediately after lens freeze and replay.
- **Guess first, learn second:** predictions, confidence, and surprise scoring at step *t* use pre-update state.
- **Pure evaluation:** greedy evaluation runs on a deep-copied `eval_mode(True)` snapshot in a separate `eval_env` worker process — zero learning, zero memory writes, `eps=0`, count bonus off, traces reset per episode.
- **Fair comparisons:** identical post-warm-up raw-frame budgets, shared bit-identical frozen lenses per `(env, seed)`, validation seeds for tuning only, test seeds untouched until frozen config. Failed runs are marked invalid or archived, never silently overwritten.

## Repository map

- `ARCHITECTURE.md` — exact GAR-1 equations, shapes, defaults, and switches (kept in sync with `gar/core/`).
- `protocol_gar1_pixels_v1.md` — pre-registered hypotheses H1–H5, budgets, baselines, and kill rules.
- `gar/core/` — environment-agnostic GAR-1 implementation.
- `envs/` — isolated worker subprocesses, localhost TCP length-prefixed protocol (each worker runs under its own venv interpreter), wrappers, and switch machinery.
- `baselines/` — MFEC, CleanKNN_HC, Random, and fixed-prior baselines.
- `exp/` — single-run runner with resume, sequential matrix runner, calibration, and dashboard.
- `tests/` — unit, firewall, evaluation-purity, and worker lifecycle tests.
- `reports/` — phase-gate reports and small plots from logged data.
- `results/` — git-ignored raw logs, configs, hashes, and checkpoints.

## Environments and reproduction

Three isolated interpreters are recorded in the local, git-ignored `env_paths.json` (created by `scripts/setup_envs.sh` or `scripts/setup_envs.ps1`):

- **Agent** (`.venv` or existing working CUDA PyTorch ≥ cu128): PyTorch, NumPy, PyYAML, pytest, matplotlib, psutil, Pillow. Never imports `gymnasium`.
- **Pong + Maze** (`.venv-gym`): `gymnasium>=1.0`, `ale-py>=0.9` (bundled ROMs), `minigrid`, Pillow.
- **Mario** (`.venv-mario`, Python 3.13): `gym-super-mario-bros==9.1.0`, `nes-py==9.0.1` binary wheels only.

Quick checks:

```bash
python -m pytest -q -m "not mario"
python -m exp.run_train --env pong --arm GAR1 --schedule stationary --seed 0 --budget 5000
```

## Research phase status

- **Phase A** — scaffold, workers, exact GAR-1, baselines, unit tests (27 passed, 0 skipped, Mario included), and smoke benchmarks on Pong, Maze, and Mario: **complete — gate passed; see [`reports/phase_a_report.md`](reports/phase_a_report.md)**. Repository is stopped at the Phase A gate awaiting researcher approval.
- Phase B (validation-only calibration and freeze) — pending gate approval.
- Phases C–E (Pong main comparisons, Maze ablations/H3, Mario stress test) — not started; this repository does not auto-proceed past phase gates without explicit instruction.

## Reports

- Phase A: [`reports/phase_a_report.md`](reports/phase_a_report.md)
