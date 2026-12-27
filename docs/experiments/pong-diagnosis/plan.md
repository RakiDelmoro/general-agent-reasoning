# Pong Diagnosis Plan — Validation Seeds Only (pre-run)

Committed **before** running `experiments/diagnose_pong.py`. Triggered by researcher request after Phase B's negative substantive H2 validation evidence and default GAR-1's near-floor Pong returns. **No test seeds `[0..4]` are used** (`assert_validation_seeds` firewall). **`gar/core/` and `configs/gar1_default.yaml` and `configs/gar1_v1_frozen.yaml` are untouched.** This is a diagnostic investigation on validation streams, not a new pre-registered hypothesis test and not tuning on test data.

## Questions to answer with measurements

1. **Is `-20.5` to `-21` a generic action-set floor or specific to GAR-1's learned policy?**
   - Run constant-action policies `NOOP` (0), `FIRE` (1), `UP` (2), `DOWN` (3) and uniform random for `3,000` live decisions on validation seeds `101` and `102` (`reset(seed=S+500000)`). Measure mean episode return, points scored, episode length in decisions and raw frames.
2. **Is Surprise non-activation caused by (a) small/absent error change in `W[a]` predictions, (b) `noise2` EMA self-normalization, (c) online RLS `W` adaptation erasing error, (d) confidence gate vetoes, or (e) the `h_on=5` consecutive-step persistence filter?**
   - Matched counterfactual stream pairs starting from the **same shared warm-up and same live seed** (identical pre-switch trajectory until `t1` when schedules match):
     - Seed `101`: default config `stationary` vs `val_aba` (Switch 1 `UP`↔`DOWN` at total decision step `t1 = 6181` → `4,181` post-warm-up pre-switch decisions, then `4,500` post-switch live decisions = `8,681` total per stream). *(Revised to 4,500 post-switch steps before any probe stream completed so all 6 streams fit the launch budget after the first attempt crashed on a summary-key typo after finishing its live loop.)*
     - Seed `102`: default config `stationary` vs `val_aba` (`t1 = 7745` → `5,745` pre-switch decisions + `4,500` post-switch = `10,245` per stream).
     - Seed `101` with Phase B frozen-candidate thresholds (`g3`: `open=9.51, close=1.4, tau_close=0.0302`): `stationary` vs `val_aba` (same lengths as seed 101 default).
   - Because stationary and `val_aba` runs on the same seed start from identical shared warm-up and identical RNG seeds and use identical action mappings before `t1`, their trajectories are counterfactually matched before `t1` and diverge only from `t1` onward (modulo diagnostic independence — `ProbeGAR1` is verified non-interfering).
   - Read-only per-step measurements: chosen action, `beta`, `d1`, `s_t`, `s_fast`, referee `mode`, `conf_mem`, `conf_rb`, `was_confident_raw`, `consec_high_conf`, online `e_sq` (split into static first `d_f` vs motion-delta second `d_f` feature halves), **frozen-`W(t1)` counterfactual `e_sq`** (error against `W` cloned at `t1` to separate RLS adaptation from environmental mismatch), **all-action pre-update predicted errors** `e_sq(a' for a' in 0..3)` from `predict_batch`, action-identifiability (`argmin_a' e_sq(a') == a_t`), UP/DOWN action-swap log-error ratio `log(e_sq(a_t)/e_sq(swap(a_t)))` on steps with `a_t in {2,3}`, and action-value spreads (`q_rb`, `q_mem`, `q_blend`, covered action count every 10 steps).
   - Compare windows `[t1-4000, t1)` (pre) vs `[t1, t1+4500)` (post) on `val_aba` against the **same post-warm-up index window** on matched `stationary` control. Window online training reward rate (`train_mean_step_reward` from `r_t`) is reported alongside saturated `-21` episode return.
3. **Value signal and policy behavior diagnostics:**
   - Action histogram (`a_t` frequencies across 0..3) and fraction of steps differing from greedy argmax (ε exploration rate) to see policy collapse onto NOOP/FIRE/etc.
   - `beta` distribution (`exp(-(d1/tau_close)^2)`) and `q_rb`/`q_mem`/`q_blend` cross-action spreads to see whether memory or Rule Book values drive decisions and whether action scores separate meaningfully.
   - Greedy eval at end of each diagnostic stream on `permA` and `permB` (3 episodes each at eval seeds `7000..7002`, max 20k raw frames/episode).

## Safeguards and budget

- Non-interference proven by `tests/test_diagnose_probe.py`: `ProbeGAR1` and plain `GAR1` on identical observations after shared warm-up produce identical actions and bit-identical `model.W`, `model.P`, `memory.Q`, and referee mode (`pytest` run pre-commit: 4 passed including firewall tests).
- Per-step runtime assertion `abs(probe_e_sq - tel['e_sq']) < 1e-4` verifies the probe's `z_next` matches agent's exact transition feature.
- Per-stream live safety cap `600 s`; global launch guard stops starting new streams after `28 * 60 - 260 = 1,420 s` (23.7 min) from start; any unlaunched streams logged in `diag_log.jsonl`. Expected total ~20–24 min.
- Outputs: `results/pong_diagnostics/*.npz`, per-stream JSONs, `diagnostics_summary.json`. Tracked summary, plots, and report (with Negative & Null Results and Limitations) written afterward to `docs/experiments/pong-diagnosis/`.
