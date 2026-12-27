# Phase C — Week-1 Pong Results (Core Arms, Test Seeds)

**Phase status:** Completed (focused cutover scope: Priority-1 core arms + NoSurprise twin on stationary and `aba_switch` schedules).
**Gate status:** **STOP at Phase C gate.** H1 is **Falsified** and H2 is **Not Supported** on the tested cells; Phases D (Maze), E (Mario), and optional-module ablation sweeps remain **blocked** by the pre-registered H1 kill rule (`protocol_gar1_pixels_v1.md`, §10).

## Reproducibility & Provenance Block

- **Environment:** `ALE/Pong-v5`, `frameskip=1` inside ALE with custom `FrameSkipWrapper(skip=4)` (4 raw ALE frames per decision step), `repeat_action_probability=0.0`, 64×64 grayscale uint8 luminance-max-pooled pixels.
- **Reward mode:** native raw ALE reward summed over the 4-frame skip (`env` mode). Scores are `-21` (0 points scored), `-20` (1 point scored), etc., up to `+21`.
- **Frozen GAR-1 config:** `configs/gar1_v1_frozen.yaml` — SHA-256 `8353b4c582b042088703ea63fe042bf191e5f134f9182365c55247a3fa897d3d` (short `8353b4c5`). Never edited after freezing.
- **Warm-up protocol:** every arm replayed the **exact same 2,000-decision (8,000-raw-frame)** shared random-policy warm-up file per seed via `run_shared_warmup` **before** the live training loop. All budgets below count **post-warm-up live raw environment frames**. Greedy evaluations run on separate persistent `eval_env` instances at fixed seeds `[7000, 7001, 7002, 7003, 7004]` (`eps=0`, zero learning) and consume **zero** training frames.
- **Frozen lens verification (SHA-256 prefixes of F, mu_f, sigma_f):**
  - Seed 0: `b35f546533b3…` — **1 unique hash across GAR-1, Pure Rule Book, NoSurprise, and MFEC** (`lens_unchanged_since_freeze=True` on every run).
  - Seed 1: `dd75db226dec…` — **1 unique hash** across feature arms.
  - Seed 2: `16607215bca1…` — **1 unique hash** across feature arms.
- **Seeds and `n_seeds` per cell:**
  - Stationary: **n=3** test seeds `{0,1,2}` for `GAR1_frozen`, `MFEC`, `Pure_RuleBook_RLS`, and `Random`; **n=1** (seed 0 only) for `no_surprise_no_consol` (its seeds 1 and 2 were deferred when the researcher approved the focus cutover, and stationary H1 was already decided).
  - `aba_switch`: **n=2** test seeds `{0,1}` for `GAR1_frozen` and `no_surprise_no_consol` (all planned core `aba_switch` cells completed).
  - Seeds `{3,4}` were **not** run (protocol allows `{0,1,2}` minimum and wall-clock budget priority).
- **Git commits recorded in `run_meta.json`:** all 17 runs started with `git_dirty_at_start = False`. Recorded commits are `039c8de2`, `5075624e`, `84f942f8`, `d70ee77f` (pre-re-attribution hashes) and `7168f864` (post-re-attribution hash). Per request of the researcher, the 24 local unpushed commits were re-attributed to `Raki Delmoro <rakidelmoro@hotmail.com>` and pushed before the last cells ran; file-tree contents were verified byte-identical by tree hash and `gar/core` + `gar1_v1_frozen.yaml` never changed across any of these commits.
- **Invalidated/aborted run excluded:** `results/phaseC_pong_GAR1_frozen_stationary_s0` (aborted at ~1 min pre-launch, `INVALID_REASON.txt` present, 0 eval rows, never deleted) was excluded; clean replacement `..._s0_r1` completed all 250,000 frames (`post_warmup_decisions = 62,507`).
- **Budget vs decision steps:** checkpoint raw-frame budgets `[25k, 50k, 100k, 250k]` correspond to post-warm-up decision counts of approximately `[6,250, 12,500, 25,000, 62,500]` (exact first-hit values, e.g. seed 0: `25,001` raw / `6,251` post-warm-up decisions at `total_decision_step = 8,251`).

## H1 — Stationary Greedy Return (Primary Table, Mean ± Std, Min–Max)

Budgets are **post-warm-up raw frames**. Each cell value is the mean of **5 greedy episodes** on fixed eval seeds `[7000..7004]` per seed.

| Arm | `n_seeds` | 25,000 (≈6.25k dec) | 50,000 (≈12.5k dec) | 100,000 (≈25k dec) | 250,000 (≈62.5k dec) |
|---|---:|---|---|---|---|
| **`MFEC`** | 3 | **-18.07 ± 0.62** [-18.6, -17.2] | **-18.27 ± 1.81** [-20.6, -16.2] | **-19.27 ± 0.52** [-20.0, -18.8] | **-18.07 ± 1.76** [-19.6, -15.6] |
| `Random` | 3 | -20.40 ± 0.00 [-20.4, -20.4] | -20.40 ± 0.00 [-20.4, -20.4] | -20.40 ± 0.00 [-20.4, -20.4] | -20.40 ± 0.00 [-20.4, -20.4] |
| **`GAR1_frozen`** | 3 | **-20.67 ± 0.47** [-21.0, -20.0] | **-20.33 ± 0.47** [-21.0, -20.0] | **-21.00 ± 0.00** [-21.0, -21.0] | **-21.00 ± 0.00** [-21.0, -21.0] |
| `Pure_RuleBook_RLS` | 3 | -21.00 ± 0.00 [-21.0, -21.0] | -21.00 ± 0.00 [-21.0, -21.0] | -21.00 ± 0.00 [-21.0, -21.0] | -20.67 ± 0.47 [-21.0, -20.0] |
| `no_surprise_no_consol` | 1 | -21.00 (s0) | -21.00 (s0) | -21.00 (s0) | -20.00 (s0) |

![H1 greedy curves](phase_c_h1_greedy_curves.png)

- **`GAR1_frozen` at 100k and 250k:** 0 points scored in **every one of the 30 greedy games** across all 3 seeds (`-21.0` on all 15 episodes at 100k and all 15 at 250k).
- **Compared with pre-registered H1 bars:** `GAR1_frozen` fails to beat `Random` (`-20.40` on all seeds/budgets) and fails to beat `Pure_RuleBook_RLS` (ties `-21.00` at 100k; slightly better `-20.33` vs `-21.00` at 50k, `-20.67` vs `-20.67` at 250k — mixed/noisy floor effects, never reaching 1 point per game on average). It is decisively outperformed by `MFEC` (`-18.07` vs `-21.00` at 250k; `+2.93` return advantage = **2.93 more points per game** on identical frozen keys).
- **H1 verdict: FALSIFIED.** **Kill rule triggered:** stop adding optional modules and do not start Maze (Phase D) or Mario (Phase E) sweeps.

## H2 — Surprise Plasticity on A → B → A (`aba_switch`)

**Ground-truth switch schedule (scorer-only — NEVER given to the agent; logged from `switch_log.csv`):**
UP and DOWN reduced actions (`2` and `3`) are permuted via `[0, 1, 3, 2]`; reward rule unchanged.

| Seed | Regime A→B (`Switch 1`) raw frames after warm-up | Regime B→A (`Switch 2`) raw frames after warm-up | Active regime at 25k / 50k / 100k / 250k checkpoints |
|---|---:|---:|---|
| 0 | **55,177** (decision step 15,796 total) | **117,692** (decision step 31,425 total) | A / A / **B** / A |
| 1 | **60,866** (decision step 17,217 total) | **137,900** (decision step 36,477 total) | A / A / **B** / A |

- Because of the schedule's random draws, **50k lands in regime A (just before Switch 1)** and **100k lands inside regime B**, while **250k is back in regime A**.
- At checkpoints, evaluation ran under the **currently active control rule** (`eval_perm_id` column: `0` at 25k/50k/250k, `1` at 100k). Note a physical subtlety: because greedy evaluation is *greedy* (`eps=0`, frozen memory values learned from earlier experience) and Paddle-UP mapping depends on actions taken, evaluating a policy trained mostly under perm A while perm B is active measures transfer under the new mapping, not fresh greedy behavior adapted to B.

| Arm (`aba_switch`) | `n_seeds` | 25,000 (regime A) | 50,000 (regime A, pre-switch) | 100,000 (regime B) | 250,000 (regime A restored) |
|---|---:|---|---|---|---|
| **`GAR1_frozen`** (Surprise ON) | 2 | **-20.50 ± 0.50** [-21.0, -20.0] | **-20.00 ± 0.00** [-20.0, -20.0] | **-20.50 ± 0.50** [-21.0, -20.0] | **-20.50 ± 0.50** [-21.0, -20.0] |
| `no_surprise_no_consol` (Surprise OFF) | 2 | **-20.50 ± 0.50** [-21.0, -20.0] | **-21.00 ± 0.00** [-21.0, -21.0] | **-21.00 ± 0.00** [-21.0, -21.0] | **-20.00 ± 1.00** [-21.0, -19.0] |

![H2 eval and s_fast diagnostics](phase_c_h2_sfast_and_greedy.png)

**Surprise activity during `aba_switch` (GAR1_frozen):**
- Seed 0: Surprise time **0.131%**, **3** openings, **0** chapter tags.
- Seed 1: Surprise time **0.093%**, **2** openings, **0** chapter tags.
- (`use_chapter_tags: false` in the frozen config, so chapter tags are 0 by switch design, not by absence of episodes.)

**H2 verdict: NOT SUPPORTED on tested cells (n=2 seeds; kill-rule condition met).**
- Post-switch greedy performance difference is tiny (0.5 points at 100k with overlapping ranges: `GAR1` [-21, -20] vs `no_surprise` [-21, -21]) and reverses in direction after return to A (`no_surprise` -20.00 vs `GAR1` -20.50 at 250k). Both arms sit at the 0–1 point floor.
- Stationary false-alarm control **is** clean: stationary Surprise time was `0.23%`, `0.23%`, `0.91%` (<2% threshold on all seeds). However, surprise-gated plasticity provided **no demonstrated benefit** on hidden control swaps at these budgets.
- Under the pre-registered H2 kill rule, we report **Surprise gating as unhelpful for this setting** and do **not** tune thresholds on test seeds to manufacture a win.

## Stationary False-Alarm & Chapter Summary (`GAR1_frozen` and rule-book arms)

| Arm | Seed | Surprise time % | Surprise openings | Chapter tags |
|---|---:|---:|---:|---:|
| `GAR1_frozen` | 0 | 0.253% | 4 | 0 |
| `GAR1_frozen` | 1 | 0.232% | 3 | 0 |
| `GAR1_frozen` | 2 | 0.912% | 10 | 0 |
| `Pure_RuleBook_RLS` (referee still runs) | 0 | 0.261% | 3 | 0 |
| `Pure_RuleBook_RLS` | 1 | 0.278% | 2 | 0 |
| `Pure_RuleBook_RLS` | 2 | 1.177% | 10 | 0 |
| `no_surprise_no_consol` | 0 | 0.000% | 0 | 0 |
| `MFEC` (no referee) | 0, 1, 2 | 0.000% | 0 | 0 |

## Compute Overhead, Memory & Throughput (Logged Numbers Only)

| Arm | Decisions/s (live) | Raw frames/s | Peak GPU memory MB | Tidy count | Cumulative tidy ms | Tidy % of train wall time | Final memory size |
|---|---:|---:|---:|---:|---:|---:|---:|
| `GAR1_frozen` (stationary range, n=3) | 66.6 – 87.6 | 266 – 351 | 398.1 | 44 – 51 | 28,353 – 33,396 | **3.32% – 4.66%** | 20,000 (cap hit) |
| `GAR1_frozen` (`aba_switch`, n=2) | 68.4 – 87.0 | 274 – 348 | 398.1 | 47 – 53 | 36,185 – 36,503 | **3.96% – 5.08%** | 20,000 (cap hit) |
| `Pure_RuleBook_RLS` (stationary range) | 72.8 – 89.5 | 291 – 358 | 398.1 | 49 – 51 | 34,179 – 36,097 | 3.98% – 5.11% | 20,000 (`policy.use_memory=false` forces `beta=0` in value blending; `observe()` still calls `memory.learn_transition` as in default GAR-1, so memory tensors are written but never used for actions) |
| `no_surprise_no_consol` | 79.3 – 90.1 | 317 – 360 | 398.1 | 0 | 0 | 0.00% | 20,000 |
| `MFEC` | 119.3 – 147.0 | 477 – 588 | 133.5 – 136.0 | N/A | N/A | N/A | 20,000 |
| `Random` | 473 – 755 | 1,892 – 3,018 | 0.0 | N/A | N/A | N/A | N/A |

All `GAR1_frozen` runs ended with `memory.size = 20,000` (LRU eviction active at 250k raw frames) and `evicted_visits` accounting preserved by unit invariants.

## Verdict Summary

- **H1 (Core beats null and smooth-only baselines on Pong):** **Falsified** on n=3 test seeds. GAR-1 core never exceeds 1 point in a game at 100k/250k and loses to Random and MFEC; ties Pure Rule Book at 100k/250k.
- **H2 (Surprise plasticity earns its place on A→B→A):** **Not Supported (kill-rule condition met)** on n=2 test seeds. False-alarm rate is low (<2% stationary), but post-switch greedy benefit is absent/noise-level at the task floor.
- **Kill rules active:** Phases D (Maze) and E (Mario) and optional-module ablations remain **blocked**.

## Negative & Null Results

1. **GAR-1 core scored 0 points in 30/30 greedy episodes** at 100k and 250k stationary frames (`-21` every game), doing worse than a uniform random policy (`-20.4`) and far worse than MFEC (`-18.07`) on identical frozen visual keys.
2. **Surprise gating did not help A→B→A adaptation** on seeds 0–1 and did not prevent both arms from remaining at the 0–1 point floor. Stationary false-alarm rate was low (`0.23–0.91%`), so the issue is not over-triggering — it is lack of useful learning signal/action value credit.
3. **Consolidation / Quiet Tidy-Up ran ~50 times per run and cost 3.3–5.1% of live training wall time** without measurable return benefit on GAR-1 here.
4. **`no_surprise_no_consol` (which still uses Rule Book trust-blending and 1-step Bellman memory updates, minus consolidation) also stayed at `-20` to `-21`** — removing Surprise plasticity and consolidation alone does not unlock scoring.
5. **Scrapbook saturates to 20,000 notes by 250k frames**, indicating extensive fine-grained key fragmentation under `merge_dist = 0.002`.

## Limitations

1. **Small seed counts on two cells:** `aba_switch` used **n=2** seeds and stationary `no_surprise_no_consol` had **n=1** seed (researcher-approved focus cutover). Seeds 3 and 4 were not run. Tiny differences of 0.5–1.0 points at the -21/-19 ceiling are noise-level with these n's.
2. **Floor ceiling effects on H2:** greedy returns are restricted to `-21` and `-20` (0–1 points scored). H2 "non-recovery" and H2 "tied recovery" cannot be distinguished cleanly when the baseline never learns to score reliably in the first place; H2 is secondary to solving the H1 credit-assignment floor.
3. **Checkpoint timing relative to random switch times:** `SwitchSchedule` draws `t1 ~ UniformInt[15000, 20000]` and compares `t1 <= agent.decision_count` (total decision steps **including** the 2,000 shared warm-up decisions replayed off-env). Because the 2,000 warm-up decisions did not step the live env, Switch 1 occurred after `t1 - 2,000 = 13,796` (seed 0) and `15,217` (seed 1) live decisions — i.e., **55,177 and 60,866 post-warm-up raw frames**, well below 150k raw frames. As a result **50k evaluates just before Switch 1 (regime A)**, **100k evaluates inside regime B**, and **250k evaluates after return to A**, leaving no fixed checkpoint immediately (e.g. +5k raw frames) after either switch.
4. **Eval protocol under regime B:** at 100k, greedy eval was run with perm B active on policies whose greedy action values were largely formed under perm A; all arms and both schedules share this exact convention, so comparisons remain fair.
5. **`Pure_RuleBook_RLS` memory writes:** with `policy.use_memory=false`, `beta=0` on every policy value blend, so Scrapbook values cannot affect its actions; its `surprise_time_pct` reflects referee scoring that still runs as specified.

## Future Next Steps (Gated on Researcher Approval — Nothing Auto-Started)

Documented with full rationale in `docs/proposals/mfec_findings_and_future_research.md`:
- **P0 — Offline checkpoint value-trace diagnosis** (zero new training, zero new environment frames): load saved `ckpt_250000.pt` snapshots of `GAR1_frozen` and `MFEC` on seeds 0–2 and record `q_mem`, `q_rb`, `beta`, chosen actions, and state-action Q rankings. Tests whether failure lies in value target quality vs exploration/lookup.
- **P1 — Pre-registered `Pure_Scrapbook` baseline** (`model.use_rulebook=false`, `force_beta=1.0`, Surprise/consolidation off) on seeds 0–2 (~50–55 min): directly compares **online 1-step Bellman updates** (`GAR-1` memory rule) against **episode-end Monte Carlo returns** (`MFEC`) on identical frozen keys, with the Rule Book completely removed.
- Any architectural change (e.g., multi-step TD or Monte Carlo return backups in Scrapbook, return normalization, exploration tie-breaking) is a **named variant switch default OFF** and requires explicit researcher approval before any test-seed run.

## Layman's terms (plain-English summary)

- **Everything we set out to run for Phase C's core tests has now finished cleanly**, with no leftover worker processes. Only the small live-dashboard server is still running so you can browse the completed runs at `http://localhost:8765`.
- **Normal (unswapped) Pong — the main test:** GAR-1 scored **zero points in all 30 test games** at the big budgets (100,000 and 250,000 frames). It did slightly worse than randomly mashing buttons and much worse than **MFEC**, which averaged scoring about **3 points per game** on the exact same "eyes" (same frozen visual features). So the main hypothesis H1 **failed**.
- **Hidden button-swap Pong (`A → B → A`):** we tested GAR-1 with Surprise ON against its No-Surprise twin on 2 seeds. Both stayed stuck near 0–1 points per game. GAR-1 rarely panicked when buttons swapped (only 2–3 tiny surprise bursts in 250,000 frames, and false alarms on normal play stayed well under 1% — both very low), **but that calm didn't translate into better play**. So H2 is also **not supported**.
- **Memory housekeeping ("Tidy-Up") costs real time without payoff here:** it triggered ~50 times per run, ate about **3–5% of training time**, and GAR-1's memory filled all 20,000 slots without learning to score.
- **Our safety rules worked as designed:** because GAR-1 couldn't beat random play on basic Pong, we **did not** start Maze, Mario, or extra fancy feature add-ons, and we did not tweak GAR-1's brain on test seeds.
- **Two ready-to-run diagnostics are waiting for your yes:**
  1. **P0 (no new games played, ~10 min):** peek inside the already-saved GAR-1 brains and print what they think each button is worth during play — to see whether their memory's action scores are wrong or being ignored.
  2. **P1 (~55 min of training):** run a pure "Scrapbook-only" agent that uses the exact same memory rule as GAR-1 (learn from the immediate next step) with the Rule Book turned completely off, right next to MFEC (which learns from the whole game's final score). That directly tests whether the *one-step-at-a-time* memory update is why GAR-1 can't score while MFEC can.
