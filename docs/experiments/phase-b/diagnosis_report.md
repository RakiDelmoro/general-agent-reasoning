# Pong Diagnosis (Phase B follow-up — validation seeds 101 & 102 ONLY)

- **Date:** 2026-12-27
- **Seeds used:** validation seeds **101 and 102 ONLY**. Test seeds `[0, 1, 2, 3, 4]` were never loaded, stepped, or evaluated.
- **Boundary of authority:** `gar/core/` and the frozen `configs/gar1_v1_frozen.yaml` were **never modified**. All instrumentation lived in a `ProbeGAR1` subclass inside `experiments/diagnose_pong.py` (unit test `tests/test_diagnose_probe.py` verifies `ProbeGAR1` produces bit-identical `W`, `P`, `Q`, mode, and action sequences to plain `GAR1` — diagnostic taps are read-only).
- **Frozen config SHA-256:** `8353b4c582b042088703ea63fe042bf191e5f134f9182365c55247a3fa897d3d` (`8353b4c5…`, unchanged — verified via `sha256sum configs/gar1_v1_frozen.yaml`).
- **Purpose:** explain *mechanistically* why Phase B validation showed (a) high stationary Surprise time (~5–11%) and (b) no reliable Surprise ON advantage on A→B, before any decision to run Phase C on test seeds.

---

## 1. Data integrity & iteration audit (full disclosure)

We never delete failed runs. Three iterations occurred; **only iteration 3 is used for every number in this report.**

| Iteration | What happened | Disposition |
|---|---|---|
| Iter 1 | Ran 1 stream then crashed on a summary dict key typo. | Archived in `results/pong_diagnostics/crashed_iter1/`. Not used. |
| Iter 2 | Completed 6 streams in 20 min, **but post-run audit caught that all 6 streams (including those labeled `stationary`) received the A→B swap**: my script constructed `vs = ValidationABASchedule(seed)` unconditionally and tested `if vs is not None` (always true). Matched stationary and A→B arrays were bit-identical after `t1` — that check is what exposed the bug. | Archived (not deleted) in `results/pong_diagnostics/iter2_vs_bug_archive/` with `ARCHIVE_NOTE.txt`; erratum appended to `docs/experiments/phase-b/diagnosis/plan.md` before re-running. Verified `experiments/calibrate.py` (Phase B) had the **correct** guard, so **Phase B results are unaffected**. |
| Iter 3 | Fixed schedule guard + added unit tests for schedule selection + hard runtime `perm_change_log` assertions (`perm_id` must be `0` on every stationary step and flip to `1` at exact `t1` on A→B), committed **before** launching (`88abe43`). All 6 streams finished and saved `.json` + `.npz` cleanly. | **Used exclusively.** Post-run script summary block then raised `KeyError` on a wrong summary dict key and assumed a `g3` seed-102 pair not in `runs_spec`; verified all invariants directly on saved arrays (all passed) and patched the post-run block in `experiments/diagnose_pong.py` (no re-run of environment rollouts needed). |

Post-run invariants independently verified on the saved iteration-3 arrays:

- `stationary` `perm_change_log` has **only** the identity entry (`perm = [0,1,2,3]`, `perm_id = 0`).
- `val_aba` `perm_change_log` is exactly `[init perm_id=0, switch perm_id=1]` at exact `t1_total_dec`.
- Matched `stationary` vs `A→B` executed action sequences have **0 differing actions before `t1`** (bit-identical pre-switch experience given same seed and lens) and **> 4,490 of 4,500 differing squared-error values after `t1`** (all three matched pairs).
- Lens frozen SHA-256 unchanged before/after every run (`lens_hash_unchanged = True` for all 6 streams).

**Stream layout (all post-warm-up):**

| Stream | Config (only override vs default) | Seed | Schedule | Steps (post-warm-up decisions) | Approx. live raw frames (×4) |
|---|---|---|---|---|---|
| `default_stat_s101` | none (open 2.5 / close 1.4) | 101 | stationary | 8,681 | 34,718 (varies by mid-window episode breaks; exact scorer raw frames in JSON) |
| `default_aba_s101` | none | 101 | A→B at `t1` (post-warm idx 4,181), runs to `t1+4,500` | 8,681 | 34,718 |
| `default_stat_s102` | none | 102 | stationary | 10,245 | 40,978 (exact in JSON) |
| `default_aba_s102` | none | 102 | A→B at post-warm idx 5,745 | 10,245 | 40,978 |
| `g3_stat_s101` | `open_thresh=9.51, close_thresh=1.4, tau_close=0.0302` (Phase B grid cell 3) | 101 | stationary | 8,681 | 34,718 |
| `g3_aba_s101` | same (`g3`) | 101 | A→B at post-warm idx 4,181 | 8,681 | 34,718 |

Plus fixed-action reference policies (`NOOP=0`, `FIRE=1`, `UP=2`, `DOWN=3`, uniform random), run for 3,000 decisions each on seeds 101 and 102 with identity perm.

---

## 2. Finding 0 — Environment physics is genuine (not an environment bug)

Before interpreting policy returns, we verified the environment outside any agent:

1. **Controller mapping is correct:** reduced action `2` moves the agent's green paddle (on the **right** side of the screen, `x≈141/210` native, `x≈43–45` in the 64×64 image) **UP**; reduced action `3` moves it **DOWN**; `0` is NOOP and `1` is FIRE. Verified from exact `ale.clone_state()` snapshots (`ale.act(action.value, 1.0)`) and on `WorkerClient` where mid-stream `set_perm([0,1,3,2])` flips `perm_id` `0 → 1` and immediately reverses paddle response.
2. **A→B `(2,3)` swap genuinely swaps UP/DOWN physics.** Verified on two parallel workers stepping identical forced action sequences: post-swap frames diverge while pre-swap frames are identical.
3. **`-21.0` is the true Atari Pong floor.** Every fixed policy (`NOOP`, `FIRE`, `UP`, `DOWN`, uniform random) loses **21–0** (`return = -21.0`, `0` agent points) on both seeds. Constant policies finish a game in **exactly 764 decisions (3,056 raw frames)**. Even a simple pixel ball-centering tracker scored `-19` (2 points scored per game) in a crude check.
4. **Pong rhythm shapes everything:** GAR-1 concedes points frequently — points occur roughly every ~35 decision steps (140 raw frames). Screens are nearly static for stretches right after a point and most variable when the ball reaches paddles and bounces (rallies).

---

## 3. Finding 1 — Stationary false surprise is caused by rare rallies vs abundant serve play

On stationary Pong (`default` thresholds 2.5/1.4, pooled seeds 101 and 102), splitting live steps by time since the last scored point (`r_t != 0`):

| Steps since last point | Share of all steps | Mean `e_sq` | Median `e_sq` | p95 `e_sq` | Mean `s_fast` | `% s_fast > 2.5` | `% steps in Surprise mode` |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0–10 (serve / post-point) | 24.1% | 0.194 | 0.070 | 0.35 | 0.45 | 1.93% | 6.16% |
| 10–25 | 36.1% | 0.173 | 0.065 | 0.71 | 0.31 | 0.60% | 2.02% |
| 25–40 | 23.7% | 0.339 | 0.084 | 1.58 | 0.46 | 3.66% | 2.01% |
| **40–70 (active rallies)** | **8.3%** | **1.742** | **0.785** | **6.00** | **2.73** | **40.26%** | **25.99%** |
| **70+ (long rallies)** | **7.8%** | **2.550** | **1.459** | **8.51** | **4.11** | **62.45%** | **55.05%** |

**Mechanism:**
- About **84% of GAR-1's experience** is slow serve-phase play with tiny prediction error (median `e_sq ≈ 0.07`). That pulls `noise2` (EMA with 0.999 decay, normalized by `noise2` itself in `s_t`) down to roughly `0.3–0.4`.
- The ~16% of steps in **longer rallies** (normal physics, just harder ball motion to predict) have mean `e_sq` **5–15× larger** (`1.74–2.55` mean, p95 up to `8.5`). Smoothed `s_fast` (`alpha=0.2`) then exceeds `open_thresh = 2.5` in bursts lasting up to **52–54 consecutive steps** (threshold to open is only `h_on = 5`).
- Result: default GAR-1 opens Surprise **15–18 times** and spends **8.8–9.4%** of all live decisions in Surprise mode on **stationary, unchanged physics** (pooled over the full streams; pre-switch 4k window had 10.2% on seed 101 and 4.8% on seed 102). That far exceeds the `<2%` stationary false-alarm target.

![Serve vs rally false surprise](diagnosis/fig_d1_serve_vs_rally_false_surprise.png)

---

## 4. Finding 2 — The confidence gate is almost non-selective on Pong

GAR-1's referee marks a step "was confident" if `max(conf_mem, conf_rb) > 0.5` where `conf_rb = clamp(EMA_lev / lev_t, 0, 1)` and `EMA_lev` is a 0.999 EMA of `lev_t` itself.

Measured on stationary pre-switch 4,000-step windows:

| Metric | Seed 101 | Seed 102 |
|---|---:|---:|
| Mean `conf_rb` | **0.974** | **0.986** |
| `% steps conf_rb > 0.5` | **97.3%** | **98.6%** |
| Mean `conf_mem` | 0.276 | 0.396 |
| `% steps max(conf_mem, conf_rb) > 0.5` (gate open) | **97.4%** | **98.7%** |
| `% of s_fast > 2.5 alarms that pass the confidence gate` | **76.6%** | **81.4%** |

Because `EMA_lev` tracks `lev_t` by construction, their ratio hovers around 1.0 regardless of whether the model's prediction is actually right. `confidence_gate_in_referee` blocks only ~20% of stationary alarms and is **not** an absolute competence check.

---

## 5. Finding 3 — The true UP↔DOWN swap causes a real action-consequence error that `s_fast` mostly misses

### 5.1 What `s_fast` and Surprise mode do around the true swap

Aligning `stationary` and `A→B` on the **same switch clock** (`t1` post-warm-up index `4,181` for seed 101 and `5,745` for seed 102), the streams are bit-identical before `t1`. After `t1`:

- On **seed 101** in the first **250 steps after the true swap**, mean `s_fast` on A→B is **0.54** (vs **1.04** on clock-matched stationary!) and Surprise mode is **not** opened by the swap. Over `[1000, 4500)` post-switch, `s_fast` means are **0.85 (A→B) vs 0.81 (stationary)** — essentially identical.
- On **seed 102**, `s_fast` briefly exceeds 2.5 in one 250-step bin around 250–500 steps post-swap (`s_fast` ~2.6 in one bin), while from step 1,000 to 3,000 `s_fast` is **lower** on A→B (`0.3–1.7`) than on clock-matched stationary (`1.0–3.6` spike). Over the whole live run, A→B spent **less** time in Surprise mode than stationary (5.98% vs 8.81% on seed 102; 7.07% vs 9.40% on seed 101).
- For `g3` (`open_thresh = 9.51`): Surprise opens only **2 times in the entire ~8,700-step run** (0.90% Surprise time) on both stationary and A→B. Raising `open_thresh` silences false alarms by silencing **all** openings — there is **no single `s_fast` threshold on this error signal that separates the swap from stationary rallies**.

### 5.2 What DOES change sharply at the swap — action-consequence direction accuracy

At every step (before any learning update on that step), `ProbeGAR1` computed counterfactual predictions for all 4 actions from current `W`: `esq_a0..esq_a3` (squared prediction error to the actual next feature `z_next` if action `a` had been taken/predicted — evaluated after observing actual `z_next`). Define:

> **UP/DOWN direction accuracy** = on steps where executed action `a_t` is `2` (UP) or `3` (DOWN), fraction of steps where pre-update `W`'s predicted error for the **executed** action (`esq_a2` or `esq_a3`) is **smaller** than its predicted error for the **reversed vertical** action (`esq_a3` or `esq_a2`). Chance = 50%; **below 50% = model confidently predicts the opposite direction from reality**.

| Stream | Pre-switch 4,000 steps | Post-swap `[0,250)` | Post-swap `[250,1000)` | Post-swap `[1000,4500)` | Clock-matched stationary post `win_post_4k5` |
|---|---:|---:|---:|---:|---:|
| `default` seed 101 A→B | **70.9%** | **37.2%** | **34.7%** | **61.6%** | stationary stays 69.9%–77.1% across all 3 windows |
| `default` seed 102 A→B | **77.6%** | **34.4%** | **50.4%** | **72.9%** | stationary stays 75.8%–76.3% across all 3 windows |
| `g3` seed 101 A→B (Surprise off) | **76.0%** | **24.7%** | **54.0%** | **70.1%** | stationary stays 78.5%–86.4% |

**Three decisive conclusions from this table:**

1. **Before switching, the Rule Book HAS learned real UP/DOWN physics** (71–78% direction accuracy, not 50%). Action information is present in the model.
2. **The hidden swap breaks those action rules sharply and immediately** — direction accuracy plunges to **25–37%** (statistically far below chance, i.e. confidently reversed) right after `t1`. But `e_sq` averaged over all 512 `z` dimensions **does not spike** because scene/ball/serve pixels dominate squared feature error while our own paddle's vertical motion is only a small slice of the feature vector. Phase B's grid searched thresholds on a scalar (`s_t`) whose numerator averages out the exact signal that changes.
3. **Recovery happens even with Surprise plasticity OFF (`g3`).** Direction accuracy recovers back above 50% within ~1,000 steps and back toward ~70% within ~1,000–3,000 steps in **all** streams — including `g3` where Surprise almost never opens (`open_thresh = 9.51`). Steady RLS forgetting factor `rls_lambda_steady = 0.999` (~1,000-decision forgetting time constant, i.e. ~4,000 raw frames — a substantial fraction of the entire post-switch window) continuously rewrites `W` **regardless of referee mode**.

![Switch s_fast vs action consequence accuracy](diagnosis/fig_d2_switch_sfast_vs_action_consequence.png)

---

## 6. Finding 4 — Performance near the floor and module non-effect at these budgets

Greedy evaluation at end of each stream ran on separate eval workers with `snapshot_for_eval()` (`eval_mode=True`, eps=0, count bonus=0, frozen lens and weights), 3 episodes per set (`perm A` and `perm B` evaluated separately). Fixed-action baselines also ran with no learning.

| Policy / stream | Training mean episode return | Training mean ep length (decisions) | Greedy mean return under Perm A (eval seeds fixed, n=3) | Greedy mean return under Perm B (n=3) | Total Surprise openings |
|---|---:|---:|---:|---:|---:|
| Fixed `NOOP` (seed 101) | — | 764.0 | -21.0 | — | — |
| Fixed `FIRE` (seed 101) | — | 764.0 | -21.0 | — | — |
| Fixed `UP` (seed 101) | — | 764.0 | -21.0 | — | — |
| Fixed `DOWN` (seed 101) | — | 764.0 | -21.0 | — | — |
| Fixed `Random` uniform (seed 101) | — | 764.0 | -21.0 | — | — |
| `default_stat_s101` | -20.56 | 927.2 | **-21.0** (`[-21,-21,-21]`) | **-20.0** (`[-20,-20,-20]`) | 18 (9.40% mode time) |
| `default_aba_s101` | -20.25 | 1029.0 | **-20.0** (`[-20,-20,-20]`) | **-21.0** (`[-21,-21,-21]`) | 16 (7.07% mode time) |
| `default_stat_s102` | -20.73 | 887.5 | **-20.0** (`[-20,-20,-20]`) | **-21.0** (`[-21,-21,-21]`) | 15 (8.81% mode time) |
| `default_aba_s102` | -20.83 | 833.3 | **-20.0** (`[-20,-20,-20]`) | **-20.0** (`[-20,-20,-20]`) | 12 (5.98% mode time) |
| `g3_stat_s101` (Surprise ~off) | -20.78 | 879.0 | **-21.0** | **-21.0** | 2 (0.90% mode time) |
| `g3_aba_s101` (Surprise ~off) | -20.56 | 891.1 | **-21.0** | **-21.0** | 2 (0.90% mode time) |

- Every single one of the 36 end-of-run greedy episodes ended with score `0–21` (`-21.0`) or `1–21` (`-20.0`). Across all 36 greedy episodes, the agent scores **0.33 points per game on average** (12 episodes with 1 point, 24 with 0 points, always conceding 21).
- `g3` (Surprise essentially OFF) and `default` (Surprise ~6–9% of time) are **indistinguishable in greedy performance** (both between 0 and 1 points per game). Raising the threshold reduces false alarms only by turning surprise off.
- Notice `default_stat_s101` scores slightly *higher* under reversed controls B (`-20.0`) than under its own trained controls A (`-21.0`), while `default_stat_s102` shows the reverse — concrete evidence that ±1-point differences at this floor are random variance, not reliable policy skill.
- Caveat on budget: these runs reached **~35k–41k live post-warm-up raw frames**, which corresponds to Phase C's *earliest* 25k–50k checkpoints — **not** the 100k/250k budgets of the pre-registered H1 kill rule. This diagnosis does **not** prove GAR-1 never learns to score later; it proves that on the diagnosed horizon, H2's surprise mechanism neither fires selectively on rule changes nor beats its off-twin.

![Performance floor and Surprise time](diagnosis/fig_d3_performance_floor_and_surprise_time.png)

---

## 7. Exploratory signal check (proposal-only, NOT a default change)

Can a different *error quantity* (computed purely from existing closed-form tensors, zero backprop, zero env info) separate rule changes from long rallies better than `s_t = e_sq / noise2`? Two small offline probes on saved pre-update arrays (exploratory on validation seeds 101/102 only, not a frozen claim):

- Motion-half-only error normalized by its own causal EMA behaved essentially like `s_t` (still 5.5% stationary above 2.5 vs 0.02–0.15 fraction post-swap — no clean separation). Splitting static vs motion feature error does **not** solve it by itself.
- **Action-consequence direction contrast** (`e_self` vs `e_opposite_vertical` counterfactual errors already computed in Rule Book `predict_batch`) carries the real swap signal: a CUSUM accumulator on `log(e_self / e_opp)` on executed UP/DOWN steps rose from stationary mean `~0.25` to **`~1.9–2.7` mean over the first 500 post-switch steps (7–10× jump)**, first crossing threshold `h=3` within **6–89 steps after `t1`**. However, simple parameters (`k=0.1, h=3`) still produced 11–17 stationary threshold crossings over 10k steps. So direction-specific contrast is a **promising but uncalibrated proposal direction** — turning it into an opening controller with `<2%` stationary false alarms would require its own validation protocol and researcher approval behind a default-OFF variant switch.

---

## 8. Implications for Phase C and decisions needed from the researcher

Per the pre-registered protocol in `docs/protocols/` and Section 0 authority boundary, **nothing in GAR-1's default config or code has been changed**, and Phase C (test seeds) has **not** been started.

What is now known:
1. **H2 (Surprise plasticity on A→B) looks structurally unsound on global `e_sq` as specified** — not merely "wrong threshold": raising `open_thresh` to 9.51 suppresses stationary alarms to 0.9% only by suppressing switch openings too (2 openings total, zero measurable advantage over default). Global pixel-feature MSE conflates long-rally unpredictability with dynamics changes, and steady RLS (`lambda=0.999`) already adapts the model within ~1,000–3,000 steps without Surprise openings.
2. **H1 on Pong has not been tested on test seeds.** Random gets **-21.0 (0 points/game)** on Pong, so GAR-1 beating Random on greedy episode return at 100k/250k may be achievable (it already scores an occasional 1-point game at 35k), but whether GAR-1 beats **Pure_RuleBook_RLS** at 100k/250k is completely untested — and that is the pre-registered Phase C priority-1 kill-rule comparison.
3. **Pre-registered kill rule risk:** Phase C's rule says *"If GAR-1 core fails to beat Random and Pure_RuleBook_RLS on Pong at 100k/250k raw frames → STOP adding optional modules or starting Mario sweeps."* H2 is a secondary hypothesis relative to H1.

**Options for you (researcher) to choose:**

- **Option A — Proceed to Phase C exactly as pre-registered using `gar1_v1_frozen.yaml` (recommended as next baseline gate).**
  Run test seeds `[0, 1, 2]` for Priority-1 arms (and `Pure_RuleBook_RLS` first so H1's kill-rule comparison is settled early) on stationary and A→B at 25k/50k/100k/250k post-warm-up raw frames. This gives clean, pre-registered test-set verdicts on H1 and H2 with zero post-hoc threshold tinkering. Expect (from this diagnosis) that Surprise ON will not beat Surprise OFF on A→B and will show >2% stationary Surprise — we report that honestly if confirmed on test seeds. You can also explicitly authorize dropping `use_surprise_plasticity` or choosing frozen thresholds after Phase C, via versioned protocol updates.
- **Option B — Add a pre-Phase-C bounded experiment on an explicitly named default-OFF variant switch** (only with your explicit approval per Section 0; default `GAR1` untouched). E.g., `gar1_variant_action_contrast_surprise.yaml` testing an action-consequence-specific change detector (with `<2%` stationary target calibrated on validation seeds 101–103 only) vs GAR-1 default vs NoSurprise on Pong A→B. Higher risk of spending time tuning a hypothesis already showing weak causal benefit; only worth it if investigating the *surprise* component itself is your top priority over testing H1.
- **Option C — Cheap targeted H1 floor check before full Phase C matrix** (still on **test seeds**, so starting it means formally entering Phase C). Run a focused Phase C slice first (`GAR1_frozen`, `Pure_RuleBook_RLS`, `Random`, `MFEC` on stationary only at budgets up to 100k/250k) to test H1 early, then decide whether the full A→B matrix is worth the compute.

---

## Negative & Null Results

- Raising `open_thresh` from 2.5 to 9.51 did **not** produce useful surprise-triggered adaptation: it cut Surprise mode time to 0.90% and gave **identical** floor greedy scores (`-21.0` everywhere) to streams with ~6–9% Surprise time.
- Neither static-only nor motion-only normalized pixel error, nor simple log-ratio thresholding, separated true UP/DOWN rule reversals from stationary rallies in offline tests. Only action-direction-specific contrast moved strongly (7–10× CUSUM shift), and even that is uncalibrated on stationary streams.
- Greedy returns on Pong at ~35–41k raw frames are stuck at the floor (`0` or `1` point scored against 21 conceded in all 36 greedy episodes). Training reward differences (`-20.25` to `-20.83`) are mostly how long random/epsilon exploration delays losing the 21st point.
- The confidence gate formula (`EMA_lev / lev_t`) is structurally near-1 and lets 77–81% of stationary alarms through.

## Limitations

- Only **2 validation seeds** (101, 102) and **3 greedy eval episodes** per eval set; estimates of points-per-game near 0–1 have high relative variance.
- Diagnosis horizon was **~35k–41k post-warm-up raw frames** — Phase C's early budgets, not the 100k/250k H1 primary budgets. Longer-horizon learning on stationary streams is untested here.
- `Pure_RuleBook_RLS`, `Pure_Scrapbook`, and `MFEC` were not run in this diagnostic (they belong to Phase C). So we do not yet know how far `Pure_RuleBook_RLS` is from GAR-1 on H1.
- The `ProbeGAR1` counterfactual `esq_a*` metrics measure error of predicted `z_next` given alternative actions; they do not measure predicted reward accuracy `r_hat`. Reward prediction in Pong is sparse (±1 once every ~35 decisions) and may carry signal not captured by feature `z_next` error alone — untested in this diagnosis.

## Reproduction

```bash
# Non-interference and schedule unit tests (fast, no environment):
.venv/bin/python -m pytest tests/test_diagnose_probe.py tests/test_phase_b_calibration.py -q

# Offline figures and summary from saved diagnostic arrays (reads results/pong_diagnostics only):
.venv/bin/python experiments/analyze_pong_diagnosis.py

# Full environment probe streams (~20 minutes GPU; validation seeds only, refuses test seeds):
.venv/bin/python -u -m experiments.diagnose_pong --device cuda
```
