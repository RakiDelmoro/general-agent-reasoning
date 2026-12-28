# Milestone Report Template — <Milestone / Experiment ID> <Title>

**Status:** <In progress / Complete — gate verdict> | **Protocol:** [P1_EXPERIMENT_PROTOCOL.md](../research/P1_EXPERIMENT_PROTOCOL.md) (or stage-specific frozen pre-declaration path) | **Researcher approval to advance:** <pending / date>

## 1. Provenance and configuration

- Git commit(s) tested: `<full sha>` (`git_dirty` state at run start: `<False>`).
- Frozen config path(s) + SHA-256: `<path>` / `<full sha256>` (short `<12 chars>`).
- Dataset location, SHA-256, collection policy mix, and episode-disjoint split manifest hash (`train` / `validation` / `test` episode IDs and environment seeds): `<...>`.
- Encoder fitting provenance (training observations only — exact episode IDs and count of transitions used): `<...>` and lens SHA-256 (where applicable): `<...>`.
- Software versions (`python`, `torch`, `numpy`, `gymnasium`, `ale_py`, `PIL`) and device: `<...>`.

## 2. Hypotheses evaluated

| Hypothesis | Pre-registered primary metric & tolerance | Verdict (`Supported / Mixed / Falsified / Inconclusive-CI straddles tolerance / Not tested`) | Primary evidence |
|---|---|---|---|
| H<…> | … | … | … |

## 3. Results (diagnostic probes and/or MFEC downstream validation)

- Position/regression tables: report per-target MAE, RMSE, normalized RMSE, `R²`, plus macro-averages.
- Classification tables: accuracy, macro-F1, majority-class baseline.
- Uncertainty: **episode-cluster bootstrap** 95% CIs (number of independent held-out test episodes stated explicitly — never treat frames as independent samples) and paired episode-level deltas. Per-episode or per-seed distributions shown alongside means.
- Dimensionality (`d`), bytes per vector (`4d`), fitted parameter bytes, linear/nonlinear probe parameter counts, and extraction latency (median/p95 ms per frame, throughput).
- For MFEC downstream (H6): include `n_seeds`, post-warm-up raw-frame budgets and decision steps, mean ± std and min–max across seeds, paired per-seed table, frozen `sigma_k`/`merge_dist` per arm and their SHA-256s, and `MFEC_Lens_Bk` + `MFEC_Raw_A16` reference arms side by side.

| Method / Arm | Dimension | Probe / Eval metric | Value (95% CI or mean ± std) | Paired delta vs reference (95% CI) | Latency ms/frame |
|---|---:|---|---|---|---:|
| … | … | … | … | … | … |

## 4. Plots and diagnostics

Only PNGs generated from real logged results. Include prediction-vs-ground-truth scatters, error distributions, paired robustness comparisons, and/or MFEC learning curves with greedy evaluation markers.

## 5. Failed or Incomplete Runs and Invalidations

List any crashed, invalidated, or interrupted runs, their `INVALID_REASON.txt` paths, and what was fixed before clean re-runs (never silently overwrite).

## 6. Negative & Null Results

State hypotheses not supported, representations that lost information, divergences between offline probe gains and downstream MFEC performance, and modules/methods that should not be implemented further.

## 7. Limitations

State sample sizes (`n_episodes`, `n_seeds`), label calibration residuals, serve-pause / ghosting effects of frame-skip wrapper, and any protocol deviations.

## 8. Reproduction commands and artifact locations

```bash
# exact commands to collect/validate data, run tests, run experiment, and regenerate tables/plots
```

List git-ignored `results/perception/...` paths and tracked summary CSV / PNG locations. End with an explicit statement of whether the stage gate passes, stops, or halts under mandatory stop conditions.

## Layman's terms (plain-English summary)

3–8 short plain-English bullets/sentences (no unexplained jargon): (1) what we tested and found, (2) whether it worked and how strong the evidence is (including small sample sizes or inconclusive confidence ranges), and (3) what decision comes next.
