# GAR — General Agent Reasoning

A dedicated research repository for studying whether learning strictly from a **raw visual stream**, **online**, **without backpropagation**, and with **high sample efficiency** is possible and how it works.

We are starting this research cleanly **one milestone at a time**, beginning at the foundation: **Perception**.

## Fixed Research Goal (non-negotiable)

1. **Raw stream:** the agent sees only images (`uint8` 64×64 RGB produced by environment wrappers), scalar reward, and episode-end flags (`terminated`, `truncated`). Never simulator RAM, positions, velocities, task IDs, info dicts, or pre-trained encoders.
2. **Online:** batch-size-1 incremental learning as experience arrives — no replay buffer of raw experience for policy learning.
3. **Non-backpropagating:** no gradient descent or backpropagation anywhere in the agent (`gar/` and `perception/`). Only closed-form linear algebra (e.g., RLS, LSTD, ridge solutions), fixed filters, nearest-neighbor / kernel memory, and closed-form updates. Never `.backward()`, `torch.autograd`, or `torch.optim`.
4. **Sample efficiency:** learn useful representations and behavior within modest raw environment frame budgets.

## Current Milestone — P1: Perception

- **Core question:** *Can GAR transform raw environmental observations into compact, useful state representations that preserve the information needed to understand situations, predict environmental changes, and support subsequent online learning and decision-making?*
- **Current status:** **Stage 1 (Experiment P1.1: Raw Pixels vs Existing Sensory Lens) complete — stopped at the Stage 1 research gate.** Pre-registered **H1 is Falsified** on both linear and nonlinear probes: at identical 256-d size, existing Lens single-frame `f_tilde` (`B_f`) loses far more position information (mean position MAE `4.99` px) than simple `4×4` average-pooled raw pixels (`A_16`, `2.02` px), with `ball_x` MAE `8.03` vs `1.95` px. Full tables, 95% CIs, plots, and Stage 2 options in [docs/research/P1_RESULTS.md](docs/research/P1_RESULTS.md).
- **How perception is validated (two complementary pillars):**
  1. **Ground-truth diagnostic probes (offline, closed-form):** linear and random-feature nonlinear ridge probes (`torch.linalg` closed-form solutions — zero backprop) predicting evaluation-only labels (ball/paddle positions, velocity, outcomes, robustness) from representations, split strictly by whole episodes. These answer *what information is preserved or lost*.
  2. **MFEC on Pong (practical non-backprop downstream validator):** Model-Free Episodic Control (`baselines/mfec.py` — nearest-neighbor Gaussian kernel lookup on unit-normalized keys with episode-end Monte Carlo returns) is run on keys built from each representation. MFEC is already proven in this repo to learn Pong without backpropagation on these keys (unlike the full GAR-1 loop), so it is a sensitive downstream test of whether a representation supports episodic value learning — with fair distance-scale (`sigma_k`, `merge_dist`) validation controls so we test representations rather than broken kernel bandwidths. Details in `docs/research/P1_EXPERIMENT_PROTOCOL.md`.

## Prior Whole-Architecture GAR-1 Results (Preserved, Not Reversed)

GAR-1's code (`gar/core/`), game environments (`environments/`), and baselines (`baselines/`) are **kept intact** as reference baselines. Earlier whole-architecture results are preserved honestly and are **not** reversed by P1:

- Stationary Pong **H1 was falsified** on test seeds `[0,1,2]`: GAR-1 scored `-21.00` (0 points per game) at 100k and 250k post-warm-up raw frames, while MFEC scored `-18.07` on **bit-identical frozen visual lens keys**.
- A→B→A **H2 was not supported** on test seeds `[0,1]` (very low Surprise activity, but no post-switch greedy benefit at the scoring floor).
- Pre-registered GAR-1 kill rules are respected: P1 never edits GAR-1 equations/defaults and never claims to reverse those results. P1's downstream MFEC tests measure *representation quality with a fixed MFEC learner*, never "GAR-1 full architecture succeeded."
- **Git history archive:** all earlier phase reports, pre-declarations, GAR-1 matrix runners, and historical logs are preserved unchanged in git commit **`ca8a8f3`** (`git show ca8a8f3:docs/experiments/phase-c/phase_c_pong_results.md` etc.). They were removed from the active working tree on 2026-12-28 (decision D-023) so the active repo cleanly reflects GAR starting from Perception.

## Clean Repository Layout

```
README.md, AGENT.md          # goal/front door; role & working contract (including layman's-terms summaries)
configs/
  gar1_default.yaml          # default GAR-1 config (preserved; supplies stock SensoryLens settings)
  perception/                # P1 configs (added at Stage 1)
gar/                         # GAR-1 baseline code (gar/core PRESERVED — SensoryLens & adapters reused by P1)
environments/                # Game environments (Pong, Maze, Mario workers, pixel & permutation wrappers, firewall)
baselines/                   # Non-backprop baselines (MFEC — used for downstream P1 validation; others preserved)
perception/                  # Milestone P1 perception code (created at Stage 1 — isolated from gar/core)
tests/                       # GAR-1/worker/firewall invariant tests + tests/perception/ (Stage 1+)
docs/
  architecture.md            # Exact GAR-1 baseline equations & tensor shapes (reference spec of gar/core)
  decisions.md               # Append-only decision log (D-001 … D-023 …)
  research/                  # Active milestone documents (P1 audit, architecture, protocol, future results)
  templates/                 # Reusable experiment report template
results/                     # Git-ignored generated datasets/logs only (currently clean & empty)
scripts/                     # Cross-platform venv setup scripts
```

## Key Documents

| Document | Contents |
|---|---|
| [docs/research/P1_PERCEPTION_AUDIT.md](docs/research/P1_PERCEPTION_AUDIT.md) | Code-verified audit of preprocessing, Sensory Lens math, spatial pooling, history, information losses, and verified Pong evaluation-only labels |
| [docs/research/P1_PERCEPTION_ARCHITECTURE.md](docs/research/P1_PERCEPTION_ARCHITECTURE.md) | Proposed isolated `perception/` package, encoder interfaces (Methods A–D), probes, and MFEC key adapter |
| [docs/research/P1_EXPERIMENT_PROTOCOL.md](docs/research/P1_EXPERIMENT_PROTOCOL.md) | Pre-registered hypotheses H1–H6, physical tolerances, dataset/split rules, statistics, MFEC validation controls, and stop conditions |
| [docs/research/P1_RESULTS.md](docs/research/P1_RESULTS.md) | P1.1 held-out results (H1 Falsified), CIs, plots, provenance hashes, bug log, limitations, and Stage 2 decision options |
| [docs/architecture.md](docs/architecture.md) | GAR-1 baseline reference spec (`gar/core`) |
| [docs/decisions.md](docs/decisions.md) | Decision log |

## Environments and Verification

Three isolated Python environments (`env_paths.json` points to local interpreters):
- Agent `.venv` (`torch`, `numpy`, `pyyaml`, `pytest`, `matplotlib`, `PIL`) — never imports `gymnasium`.
- Pong/Maze `.venv-gym` (`gymnasium`, `ale_py`, `minigrid`, `numpy`, `PIL`).
- Mario `.venv-mario` (Python 3.13, `nes_py`, `gym_super_mario_bros`).

```bash
# If venvs need setup:
bash scripts/setup_environments.sh

# Run test suite:
.venv/bin/python -m pytest tests -q
```

Local git commits use **Raki Delmoro `<rakidelmoro@hotmail.com>`**. Virtualenvs, `results/`, `*.pt`, and `*.npz` are git-ignored. `git push` is run only when the researcher explicitly asks.
