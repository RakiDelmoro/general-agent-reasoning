# GAR Documentation

**Goal:** raw visual stream, online, non-backpropagating, sample-efficient learning.

## Active Research — Milestone P1: Perception (`docs/research/`)

| Document | Status | Purpose |
|---|---|---|
| [research/P1_PERCEPTION_AUDIT.md](research/P1_PERCEPTION_AUDIT.md) | Stage 0 complete | Verified audit of GAR-1 perception code, information losses, spatial/history behavior, and verified Pong ground-truth label sources |
| [research/P1_PERCEPTION_ARCHITECTURE.md](research/P1_PERCEPTION_ARCHITECTURE.md) | Stage 0 complete | Proposed isolated `perception/` package, encoders A–D, closed-form probes, and external-key MFEC adapter |
| [research/P1_EXPERIMENT_PROTOCOL.md](research/P1_EXPERIMENT_PROTOCOL.md) | Stage 0 pre-registered | H1–H6 hypotheses, physical tolerances, episode-disjoint dataset splits, statistics, MFEC-on-Pong validation controls |
| [research/P1_RESULTS.md](research/P1_RESULTS.md) | **Stage 2 (P1.2) complete — stopped at Stage 2 gate** | Part I: P1.1 H1 Falsified for linear/RFF readout. Part II: P1.2 H2 `Null` at 256-d; `C_8x8` finer bins help linear decoding and cosine k-NN gets sub-pixel ball localization. Tables, CIs, plots, bug logs, next-stage options |

## Baseline Reference & Decisions
- [architecture.md](architecture.md) — exact GAR-1 baseline equations and tensor shapes (`gar/core/`, preserved).
- [decisions.md](decisions.md) — append-only decision log (`D-001` … latest `D-025`).
- [templates/experiment_report_template.md](templates/experiment_report_template.md) — report template.

## Historical Archive in Git History
Closed whole-architecture phase reports (Phases A, B, C), pre-declarations, and the old GAR-1 matrix scripts were removed from the active working tree on 2026-12-28 (D-023) so GAR starts cleanly from Perception. They are preserved intact in git commit **`ca8a8f3`** (e.g. `git show ca8a8f3:docs/experiments/README.md`).
