# GAR Documentation

All human-readable research records live here so code directories stay code-only and raw outputs stay in git-ignored `results/`.

| Path | Purpose | Editing rule |
|---|---|---|
| [`architecture.md`](architecture.md) | Exact GAR-1 equations, tensor shapes, defaults, and switch semantics (1-to-1 with `gar/core/`) | Update only when code truthfully implements it; never silently change given equations |
| [`decisions.md`](decisions.md) | Numbered decision log (D-001…): context, decision, rationale, consequences, and verification evidence | Append new decisions or mark superseded; do not rewrite history |
| `proposals/` | Preserved cross-cutting findings and future research proposals outside default GAR-1 (e.g. [`proposals/mfec_findings_and_future_research.md`](proposals/mfec_findings_and_future_research.md)) | Explicitly marked as proposals/variants; never enable in default GAR-1 without researcher approval and off-by-default switches |
| [`protocols/protocol_gar1_pixels_v1.md`](protocols/protocol_gar1_pixels_v1.md) | Pre-registered hypotheses H1–H5, budgets, seeds, baselines, and kill rules | Frozen once experiments on a version start; revisions require researcher approval + new versioned file |
| [`experiments/README.md`](experiments/README.md) | Registry of all phase experiments, commit/config hashes, budgets, and links to reports | Append per completed phase gate |
| `experiments/phase-<name>/` | One self-contained folder per phase: `report.md` plus small plots and summary CSVs from logged data | Raw logs/checkpoints stay in `results/`; never commit `*.pt` or `*.npz` |
| [`templates/experiment_report_template.md`](templates/experiment_report_template.md) | Standard structure for future phase reports | Copy when starting a new phase report |

## Conventions

1. **Traceability over prose:** every reported number cites `run_id` / directory in `results/`, config SHA-256, git commit, and `n_seeds`. Plots and CSVs in `docs/` are generated only from real logged files.
2. **Default vs variant separation:** default GAR-1 math lives in `architecture.md` and `configs/gar1_default.yaml`. Experimental ideas go behind explicitly named off-by-default switches and are logged as proposals in `decisions.md`.
3. **Negative results are first-class:** every phase report must include `## Negative & Null Results` and `## Limitations`. Never headline a single best seed or best episode.
4. **Phase gates:** commits are made at phase boundaries with messages like `phase-a: ...`. Stop at each phase gate unless the researcher explicitly instructs otherwise.
