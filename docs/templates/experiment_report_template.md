# Phase <X> Report — <Title>

**Status:** <In progress / Complete — gate verdict> | **Protocol:** [`docs/protocols/protocol_gar1_pixels_v1.md`](../protocols/protocol_gar1_pixels_v1.md) | **Researcher approval for gate:** <pending / date>

## 1. Provenance and run configuration

- Git commit(s) tested: `<full sha>` (note `git_dirty` state if any).
- Frozen config path + SHA-256: `<path>` / `<full sha256>` (short `<12 chars>`).
- Reward mode: `<native_env_reward / env (dense-shaped!) / score_delta>`; frame skip: `<4 or 1>`.
- Warm-up protocol: 2,000 shared random-policy transitions replayed via `run_shared_warmup` before live loop; all budgets below count **post-warm-up live raw environment frames** (decision steps reported alongside). Shared warm-up SHA-256 per seed: `<...>`.
- Lens hashes per seed (must be identical across feature arms of same seed): `<...>`.
- Evaluation: 5 greedy episodes on separate persistent eval workers, seeds `[7000..7004]`, `eval_mode(True)` snapshots (zero learning/memory writes, `eps=0`, count bonus 0, traces reset).

## 2. Hypotheses evaluated

| Hypothesis | Pre-registered prediction | Verdict (`Supported / Mixed / Falsified / Not tested`) | Primary evidence (tables/plots) |
|---|---|---|---|
| H<…> | … | … | … |

## 3. Main results

Include `n_seeds`, raw frame budget, decision steps, mean ± std, min–max, config SHA (short), and git commit. Never headline best seed or best single episode.

| Arm | Schedule | n_seeds | Budget raw frames | Decision steps (mean) | Mean ± std | Min–max |
|---|---|---:|---:|---:|---:|---|
| … | … | … | … | … | … | … |

For Mario (Phase E), report game `score` mean & median, `progress_max`/`x_pos` median/IQR/p90/max, `flag_get` rate, and death rate alongside RunRightPrior (both variants) and Random; label dense-shaped reward separately.

## 4. Plots and diagnostics

Embed only PNGs generated from real logged CSV/JSONL files and stored in this folder (for example, relative image link to `greedy_curves.png` beside this report). A → B → A switch markers must be labeled "scorer-only (never given to agent)". Include Surprise fraction, opening count, chapter tag count, and tidy-up cost (total ms and % wall time) plus peak VRAM.

## 5. Negative & Null Results

Report null results, ablations that did not beat their off-switch twin beyond seed spread, failed schedules, and cells not completed within wall-clock caps.

## 6. Limitations

State seed counts, non-serialized emulator state on resume, representation/dimension confounds (e.g. `use_ctrl_filters` changes `d_z`/`d_k` and requires dimension-matched control if it wins), and any protocol deviations.

## 7. Reproduction commands and run IDs

```bash
.venv/bin/python -m experiments.run_matrix --env <env> --arms <...> --schedules <...> --seeds <...>
```

List raw `results/<run_id>/` directories and summary CSV path(s) stored beside this report. End with explicit statement of whether the phase gate passes, stops, or halts under kill rules.
