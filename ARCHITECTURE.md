# GAR-1 Exact Architecture Specification

This document is the 1-to-1 reference for `gar/core/`. All core classes are plain Python holding `torch.Tensor`s on `device`, running under `torch.no_grad()` / `torch.inference_mode()` (or never entering grad-enabled context). There are **no** `nn.Module` parameters, optimizers, gradients, game-specific branches, or simulator metadata inside `gar/core/`.

Default values come from `configs/gar1_default.yaml`; `gar/core/config.py` strictly rejects unknown keys and deep-merges partial overrides onto defaults.

## Notation and dimensions

- Input `rgb`: `uint8` NumPy array or tensor of shape `(64, 64, 3)`.
- `n_filters = lens.n_static + lens.n_dyn + (8 if lens.use_ctrl_filters else 0)` = 16 default (24 with ctrl filters).
- `d_f = 16 * n_filters` = 256 default (384 with ctrl filters): flattened 4×4 pooled filter response per filter.
- `d_z = 2 * d_f` = 512 default (768 with ctrl filters).
- `d_k = d_z + (2*d_f if lens.use_rhythm_traces else 0) + (12 if lens.use_cycle_tags else 0)` = 512 default; `d_k` is fixed at `__init__`.
- `d_y = d_z + 1`; `d_phi = d_z + 1` (or `d_z + 1 + d_z` when `model.use_rff_lift=True`, since fixed `d_rff = d_z`).

## Part 0 — Pixel adapter (`gar/core/adapters.py`)

For `R, G, B` float channels in `[0, 255]`:
`gray = (0.299*R + 0.587*G + 0.114*B) / 255.0`, returning `float32` `(64, 64)` on `device` in `[0, 1]`.
`gray_to_uint8(gray)` is `clamp(round(gray * 255), 0, 255).to(uint8)` (identity up to rounding for grayscale of uint8 RGB).

## Part 1 — Sensory Lens (`gar/core/lens.py`)

### Patch extraction and pooled response

Overlapping 8×8 patches, stride 4 from `(64,64)` gray:
`p = gray.unfold(0, 8, 4).unfold(1, 8, 4).permute(2, 3, 0, 1).reshape(225, 64)`.
Contrast normalization per patch over its 64 values (`unbiased=False` std):
`p_hat = (p - p.mean(-1, keepdim=True)) / (p.std(-1, unbiased=False, keepdim=True) + 0.1)`.

Given frozen `F` `(n_filters, 64)`:
`resp = einsum('fd,nd->fn', F, p_hat).view(n_filters, 15, 15)`;
`f_vec = adaptive_avg_pool2d(resp, (4, 4)).flatten()` (`d_f`);
`f_tilde = clamp((f_vec - mu_f) / (sigma_f + 1e-4), -freeze_clip, +freeze_clip)`.

### Pure z and key builders (no internal trace mutation)

- `build_z(f_tilde_t, f_tilde_prev)`: `df = 0` if `f_tilde_prev is None` else `f_tilde_t - f_tilde_prev`; `z = concat(f_tilde_t, df)` (`d_z`).
- Trace values supplied explicitly by caller (traces of `f_tilde`, length `d_f`):
  `h_fast_cur = 0.5*h_fast_prev + 0.5*f_tilde_t`, `h_slow_cur = 0.9*h_slow_prev + 0.1*f_tilde_t`.
- `build_key(z_t, f_tilde_t, h_fast_cur, h_slow_cur)`:
  - `k_raw = z_t`; if `use_rhythm_traces`, append `0.5 * concat(h_fast_cur, h_slow_cur)`.
  - If `use_cycle_tags`: `sig = int(round(1e4 * float(f_tilde_t.sum())))`; for `m` in `[2, 4, 3, 9, 5, 25]`, `phase = (sig % m) / m`, append `[cycle_tag_scale*cos(2*pi*phase), cycle_tag_scale*sin(2*pi*phase)]`.
  - `k_t = k_raw / (||k_raw||_2 + 1e-12)` (`d_k`).

### Live trace bookkeeping (identical online and in warm-up replay)

State variables on agent: `prev_f_tilde` (previous frame `f_tilde` in current episode, or `None` at episode start/end), `h_fast`, `h_slow` (trace through previous frame in current episode, zeros initially).
For frame `t`: `hf_t = 0.5*h_fast + 0.5*f_tilde_t`, `hs_t = 0.9*h_slow + 0.1*f_tilde_t`; `k_t` uses `(hf_t, hs_t)`. For next frame within the same transition, `z_next = build_z(f_next, f_tilde_t)` (motion delta of the actual consecutive pair, even on terminal frame — never bootstrapped when `terminated=True`) and `k_next` uses `hf_next = 0.5*hf_t + 0.5*f_next`, `hs_next = 0.9*hs_t + 0.1*f_next`. After `observe`: if `terminated or truncated`, reset `prev_f_tilde=None, h_fast=h_slow=0`; otherwise `prev_f_tilde = f_next`, `h_fast = hf_t` (so next `act` computes `hf_next` once, without double-applying the current frame).

### Warm-up and freeze

During `decision_count < 2000` (`lens.warmup_steps`), no Scrapbook writes, Rule Book updates, or referee steps occur. Records `(gray_u8_t, a_t, r_t, gray_u8_next, term, trunc)` are stored in temporary `warm_records` (`uint8` grayscale saves RAM and is deterministically reconverted via `gray_u8.float()/255.0`). Live `act` during warm-up draws uniform random actions from `rng_warmup` (or the supplied shared-warm-up action if `shared_warmup` was provided); `observe` ingests once — never double-counting `S_0` and never computing motion deltas across `terminated` or `truncated` pairs.

`run_shared_warmup(records)` feeds 2,000 recorded `(rgb, a, r, next_rgb, term, trunc)` tuples directly through the same `_warmup_ingest` helper without stepping the live env. Live warm-up and shared warm-up therefore run the identical freeze path at `decision_count == 2000`:

1. `S_0 = sum p_hat_t^T p_hat_t`, `count_0 = sum n_patches`, `M_0 = S_0 / count_0`. On non-terminal-or-truncated transitions (`not (term or trunc)`), `dp = p_hat_next - p_hat_t`, `S_delta += dp^T dp`, `count_delta += n_patches`, `M_delta = S_delta / count_delta`.
2. `F_static`: top `n_static` eigenvectors of `M_0` from `eigh(M_0)` (descending eigenvalue), transposed to rows.
3. `eps = max(0.01 * trace(M_0) / 64.0, 1e-8)`; `F_dyn`: top `n_dyn` eigenvectors of generalized symmetric-definite problem `M_delta v = λ (M_0 + eps*I) v`, sorted descending eigenvalue, transposed to rows. Implemented in torch without SciPy via exact Cholesky whitening: `L = cholesky(B)`, `C = L^-1 A L^-T` (symmetrized), `eigh(C)` -> `V = L^-T W` with unit-normalized columns (identical eigenpairs to `scipy.linalg.eigh(A, B)`; `torch.linalg.eigh` itself takes only a single matrix).
4. If `use_ctrl_filters`: from non-boundary transitions accumulate `C_du` (`sum dp^T onehot_a`, mean-normalized by `count_delta`), `M_uu` (`sum onehot_a outer onehot_a` per transition, mean-normalized by `count_delta`); `eps_u = max(1e-4 * trace(M_uu) / A, 1e-8)`; `S_ctrl = 0.5*(X + X.T)` with `X = C_du @ solve(M_uu + eps_u*I, C_du.T)`; `F_ctrl` = top 8 rows of `eigh(S_ctrl, M_delta + eps*I)` (descending). Append `F_ctrl` after `F_static` and `F_dyn`.
5. Stack rows into `F` `(n_filters, 64)`. Canonicalize each row's sign so the element with largest `|value|` is positive. Clone contiguous and freeze.
6. Compute pooled `f_vec` (before standardization) for all `gray_t` and all `gray_next` of warm-up records; `mu_f = mean` and `sigma_f = max(std(unbiased=False), 1e-4)` across all `2 * N_warm` vectors. Freeze `mu_f`, `sigma_f`; set `lens_frozen = True` and record SHA-256 of `(F, mu_f, sigma_f)` (checked unchanged on every later access/test).
7. Sequential replay of `warm_records` in temporal order through frozen lens, resetting traces on `terminated or truncated`:
   - Pre-update `z_hat, _, lev = model.predict_single(a, z_i)`; store `e_sq_i = mean((z_next_i - z_hat)^2)` and `lev_i`.
   - `model.rls_update(a, z_i, z_next_i, r_i, rls_lambda_steady)`.
   - `model.lstd_update(z_i, z_next_i, r_i, float(terminated_i))` (bootstrap through pure time-limit `truncated` only).
   - `v_next_max = q_blend_batch(z_next_i, k_next_i, current_chapter=0)[0].max(dim=1).values`; `memory.learn_transition(..., alpha=memory.alpha_steady, current_chapter=0)`. One causal pass.
8. Referee calibration: `noise2 = max(mean(e_sq[second half]), 1e-6)`, `EMA_lev = max(mean(lev_all), 1e-6)`, `s_fast=1.0`, `mode=STEADY (0)`, `chapter=0`, `grace_counter=grace_steps_after_warmup` (50), `last_tidy_step = decision_count_at_freeze` (2000), `size_at_last_tidy = memory.size`.
9. Reset live traces (`prev_f_tilde=None`, `h_fast=h_slow=0`, clean boundary before first post-warm-up step), clear `pending`/`has_pending`, set `warm_records=None`, release warm-up covariance temporaries, run `gc.collect()`. Lens is permanently frozen.

## Part 2 — Scrapbook (`gar/core/memory.py`)

Preallocated tensors on `device` at `max_notes=20,000`, active count `size`, plus `evicted_visits` int and `total_writes` int:
- `keys [M, d_k]` float32 unit keys, `actions [M]` int64, `Q [M]` float32, `r_bar [M]` float32, `k_next [M, d_k]` float32 unit running-mean next keys, `z_next_feat [M, d_z]` float32 unnormalized running mean `z_next`, `p_done [M]` float32 running mean `terminated`, `n [M]` int64, `last_t [M]` int64, `chapter [M]` int64.
- Visit accounting: `total_writes` increments by 1 on every `learn_transition` call and `evicted_visits` accumulates `n[slot]` of every LRU-evicted slot. Before cross-note compaction (and throughout the 50k-write integrity test), `sum(n[:size]) + evicted_visits == total_writes`; after `consolidate_merge`, merged notes' counts are summed (conserving `sum(n[:size])` and `evicted_visits` exactly while reducing note count, so `total_writes` remains cumulative historical writes). Underlying tensor objects and `.data_ptr()` never change.

### `query_batch(k_queries [B,d_k], current_chapter=0, chapter_bonus=0.25, use_chapter_tags=False)` → `(q_mem [B,A], d1 [B], std_q [B,A], covered [B,A])`

- Empty memory: `q_mem=0`, `d1=1e9`, `std_q=0`, `covered=False`.
- `D = 1 - k_queries @ keys[:size].T`; `d1 = D.min(dim=1).values`.
- Per action `a` with at least one stored note (`covered[:,a]=True`): select `k_eff=min(K, count_a)` smallest distances via `topk(largest=False)`, `w = exp(-(d^2)/(2*sigma_k^2))`; if `use_chapter_tags`, multiply `w` by `1 + chapter_bonus` when `chapter[note_id] == current_chapter` else `1`. `q_mem = (w*q).sum/(w.sum+1e-8)`, `std_q = sqrt((w*(q-q_mem)^2).sum/(w.sum+1e-8))`. Uncovered action entries of `q_mem` and `std_q` are 0. Implementation vectorizes this as masked (`+inf` for other actions) top-`min(K, size)` on rows of `d1_mat` grouped by action (non-matching neighbors get exact zero weight) and processes query rows in L2-cache-sized chunks (`2e6 // size` rows) — verified value-identical (`max diff = 0.0`) to the per-action loop.

### `learn_transition(k_t, a_t, r_t, z_next_feat, k_next, term_for_boot, v_next_max, alpha, step, current_chapter)` (+ optional precomputed scout)

Online `observe` calls `memory.scout_transition(k_t, a_t)` **before** any model or memory update on this transition to compute `kt, vals, pos, finite` (top-`min(K, size)` masked same-action cosine candidates on GPU without CPU sync), transfers referee scalars and `(finite[0], pos[0], vals[0])` together in **one** GPU→CPU transfer per learning step (reducing pipeline stalls on WSL2), then passes `precomputed` to `learn_transition` which performs the exact same neighbor Q update and merge-or-insert branch without further scalar syncs. Verified bit-identical `W` and `Q` (`max diff = 0.0`) over 400 learning steps vs the un-scouted path.

- `y = r_t + gamma*(1 - term_for_boot)*v_next_max`.
- Among active notes with `action == a_t` (if any), find `k_eff = min(k_neighbors, count_a)` nearest by cosine distance `d_i`; `w_i = exp(-(d_i^2)/(2*sigma_k^2))`; `Q[idx] += alpha * w_i * (y - Q[idx])` (in-place vector update).
- Merge-or-insert using nearest `j_star` of action `a_t` and `d_jstar`:
  - If `d_jstar < merge_dist`: merge stats into `j_star` **without a second Q blend** (`Q[j_star]` already updated above): `r_bar`, `z_next_feat`, `p_done` updated by `n_old`-weighted running means; `k_next` updated by `n_old*k_next_old + k_next` then re-normalized; `n += 1`, `last_t = step`, `chapter = current_chapter`.
  - Else insert at `size` (incrementing `size`) if `size < max_notes`, else at LRU slot `argmin(last_t[:size])` (adding its old `n` to `evicted_visits`): write normalized `k_t`, `a_t`, `Q=y`, `r_bar=r_t`, normalized `k_next`, `z_next_feat`, `p_done=term_for_boot`, `n=1`, `last_t=step`, `chapter=current_chapter`.
  - Increment `total_writes` by 1 on every call.

### `consolidate_merge(merge_dist) -> num_merged`

Within each action group, sort active indices by `(n desc, last_t desc)`. Greedily accept centers; candidate `i` merges into nearest existing center `c` iff its minimum cosine distance to current centers `< merge_dist` (no transitive chaining). Merge into `c` by `n`-weighted averages of `Q, r_bar, p_done, z_next_feat`; `k_next = normalize(n_c*k_next_c + n_i*k_next_i)`; `n_c += n_i`; `last_t_c = max(last_t_c, last_t_i)`; keep `c.chapter`. Compact surviving slots into `[0:new_size]` using temporary clones copied back **into existing tensors**; `size = new_size`; `sum(n)` is conserved exactly. Return `num_merged`.

### `soft_visit_count_batch(k_queries [B,d_k], sigma_visit) -> [B]`

If `size==0` return zeros; else `D = 1 - k_queries @ keys[:size].T` and return `(n[:size].float().unsqueeze(0) * exp(-(D^2)/(2*sigma_visit^2))).sum(1)`.

## Part 3 — Rule Book (`gar/core/model.py`)

- `phi(z)` (`make_phi`): `concat(z, [1.0])` (`d_phi = d_z+1`), or with `use_rff_lift` append `0.5*relu(z @ W_rff)` with frozen seeded `W_rff [d_z, d_z]` (`d_phi = 2*d_z + 1`).
- Per-action RLS: `W [A, d_phi, d_y]` zeros, `P [A, d_phi, d_phi]` = `I / rls_ridge_init` (`I` default).
  - `predict_single(a, z)` → `(y_hat[:d_z], y_hat[d_z], lev=float(phi @ P[a] @ phi))` where `y_hat = phi @ W[a]`.
  - `predict_batch(z_batch [B,d_z])` → `z_hat [B,A,d_z]`, `r_hat [B,A]` via `einsum('bd,ade->bae', phi, W)`.
  - `rls_update(a, z, z_next, r, lambda_rls)`: `u = P[a] @ phi`, `gain = u / (lambda_rls + phi @ u)`, `err_y = y_t - phi @ W[a]` (`y_t = concat(z_next, [r])`), `W[a] += outer(gain, err_y)`, `P[a] = 0.5*((P[a] - outer(gain,u))/lambda_rls + transpose)` (symmetrized).
- Recursive LSTD(0): `A_lstd [d_phi,d_phi]` init `lstd_ridge * I`, `b_lstd [d_phi]` 0, `theta_V [d_phi]` 0, `lstd_update_count=0`.
  `A_lstd = lstd_lambda*A_lstd + outer(phi_t, phi_t - (1-term_for_boot)*lstd_gamma*phi_n)`; `b_lstd = lstd_lambda*b_lstd + r*phi_t`; `lstd_update_count += 1`; every `lstd_solve_every` updates, solve `theta_V = solve(A_lstd, b_lstd)` (fallback `A_lstd + 1e-6*I` on `LinAlgError`). `V_batch(z) = make_phi(z) @ theta_V`.
- When `model.use_rulebook=False`: skip RLS and LSTD updates and `q_rb_batch` returns zeros (config validation requires `policy.force_beta=1.0` and `referee.use_surprise_plasticity=False`).
- `q_rb_batch(z_batch, gamma)` → `r_hat + gamma * V_batch(clamp(z_hat, -freeze_clip, +freeze_clip))` (`[B,A]`).
- `rollout(z0 [N,d_z], action_seq [N,H])` → `(rewards [N,H], z_final [N,d_z], V_final [N])` autoregressively through per-action `W` with clamp to `±freeze_clip`. `freeze_clip` is passed from lens config (`5.0`) at init.

## Part 4 — Surprise & Event Controller (`gar/core/referee.py`)

Pure FSM `Referee.step(ref_input: dict) -> dict` (returns and mutates only referee state; testable standalone). Inputs: `e_sq` (or computed as `mean((z_next - z_pred_hat)^2)`), `lev_t`, `d1_t`, `decision_step`, and `mem_size` (defaults to current step counter/size 0 for synthetic tests). Booleans: `STEADY = 0`, `SURPRISE = 1`.

Per step:
1. `e_sq = mean((z_next - z_pred_hat)^2)` if tensors given else `float(ref_input['e_sq'])`.
2. `s_t = e_sq / (noise2 + 1e-8)`; `s_fast = (1-s_fast_alpha)*s_fast + s_fast_alpha*s_t`.
3. `conf_mem = exp(-d1_t / tau_conf_d)`; `conf_rb = clamp(EMA_lev/(lev_t+1e-8), 0, 1)`.
4. `was_confident_raw = (max(conf_mem, conf_rb) > conf_thresh)`; `was_confident = was_confident_raw if confidence_gate_in_referee else True`.
5. `noise2 = noise_ema*noise2 + (1-noise_ema)*e_sq`; `EMA_lev = 0.999*EMA_lev + 0.001*lev_t`.
6. Counters: `steps_since_last_chapter += 1`; `grace_counter = max(0, grace_counter-1)`; `consec_low = consec_low+1 if s_fast < close_thresh else 0`; `calm_run_len = calm_run_len+1 if s_fast < close_thresh else 0`; `consec_high_conf = consec_high_conf+1 if (s_fast > open_thresh and was_confident) else 0`.
7. `exploring_new_flag = bool(s_fast > open_thresh and (not was_confident_raw) and confidence_gate_in_referee)`.
8. Open Surprise iff `use_surprise_plasticity and mode == STEADY and grace_counter == 0 and consec_high_conf >= h_on` → set `mode=SURPRISE, surprise_run_len=0, chapter_tagged_this_episode=False`, `surprise_opened=True` (if `model.use_cov_inflate`, add `cov_inflate_q*I` to all `P` once via callback — default False/0).
   While in `SURPRISE` (including the opening step per state machine order below): increment `surprise_run_len += 1`; tag chapter if `use_chapter_tags and not chapter_tagged_this_episode and surprise_run_len >= h_seg and steps_since_last_chapter >= chapter_cooldown` → `chapter += 1, chapter_tagged_this_episode=True, steps_since_last_chapter=0, chapter_opened=True`. If `consec_low >= h_off` → `mode=STEADY`.
   *Ordering detail:* on the step that opens Surprise, `mode` becomes SURPRISE and enters the Surprise block (`surprise_run_len` becomes 1 on opening step). Hysteresis requires `consec_low >= h_off` consecutive low steps (`s_fast < close_thresh`); dropping below close for `< h_off` steps never closes Surprise.
9. Effective rates: if `mode == SURPRISE and use_surprise_plasticity`: `lambda_rls_eff = rls_lambda_surprise`, `alpha_mem_eff = alpha_surprise`; else steady values.
10. `trigger_tidy = bool(use_consolidation and mode == STEADY and calm_run_len >= h_quiet and (decision_step - last_tidy_step) >= tidy_min_interval)`.

On episode end (`terminated or truncated`), agent resets per-episode `chapter_tagged_this_episode`? **Spec default:** `chapter_tagged_this_episode` is reset when Surprise opens (`chapter_tagged_this_episode=False` on open) and on `end_episode` (exposed `referee.on_episode_end()` which clears `chapter_tagged_this_episode` and `calm_run_len` only, leaving `mode`, `noise2`, `EMA_lev` and chapter counter untouched; `chapter` counter is monotonic across run). See tests for exact behavior.

### Quiet Tidy-Up (after current transition learning in `observe`)

If `trigger_tidy`: set `last_tidy_step = decision_step` (pre-increment decision index consistent with init), `tidy_count += 1`; time with `perf_counter()`. If `memory.size - size_at_last_tidy >= tidy_min_growth_to_merge`, run `num_merged = memory.consolidate_merge(memory.merge_dist)` else `0`; update `size_at_last_tidy = memory.size`. For `tidy_rounds` rounds: sample `idx = randperm(memory.size, generator=rng_tidy_cpu)[:min(tidy_batch, size)]` moved to device; compute `v_next_max = q_blend_batch(memory.z_next_feat[idx].clone(), memory.k_next[idx].clone(), current_chapter=referee.chapter)[0].max(dim=1).values` for the **whole batch before any Q write** (`[0]` selects `q_blend` from `(q_blend, beta)` — resolves the brief's `[1]` indexing typo); `target = r_bar[idx] + memory_gamma*(1 - p_done[idx])*v_next_max`; `Q[idx] = (1-tidy_alpha)*Q[idx] + tidy_alpha*target`. Accumulate `cumulative_tidy_ms` and log `tidy_wall_ms`, `num_merged`, `trigger_tidy` in telemetry/event log.

## Part 5 — Action Reasoning (`gar/core/policy.py`) and Agent (`gar/core/agent.py`)

### Blending (`q_blend_batch(z, k, current_chapter=0)` → `(q_blend [B,A], beta [B])`)

1. `q_mem, d1, std_q, covered = memory.query_batch(k, current_chapter, chapter_bonus, use_chapter_tags)`.
2. `q_rb = model.q_rb_batch(z, memory_gamma) if model.use_rulebook else zeros_like(q_mem)`; `q_mem_eff = where(covered, q_mem, q_rb)`.
3. Per-row `beta`:
   - `0.0` if `not policy.use_memory` (always overrides `force_beta`) or `memory.size == 0` (before override only when `force_beta is None`; explicit `force_beta` overrides trust blend — exact precedence: if `not use_memory`: 0; elif `force_beta is not None`: `force_beta`; elif `memory.size == 0`: 0; elif `use_trust_blend`: `beta = exp(-(d1/tau_close)^2)` times `exp(-mean(std_q over covered)/tau_agree)` if `use_agreement_trust`; else `beta_fixed`).
4. `q_blend = beta[:,None]*q_mem_eff + (1-beta[:,None])*q_rb`.

### Action selection

- Non-planning: `scores = q_blend[0]`; if `use_count_bonus and not eval_mode`: add scalar `count_bonus_eta / sqrt(N_soft + 1.0)` where `N_soft = memory.soft_visit_count_batch(k_t[None], sigma_visit)[0]` (spec-exact scalar formula; constant across actions so argmax-invariant, noted honestly); `a_det = argmax(scores)` (standard first-index argmax).
- Planning (`use_planning=True`): CEM over `plan_horizon` with categorical probs initialized uniform `[plan_horizon, A]`, `plan_iters` iterations of `plan_n` sequences sampled with dedicated `rng_cem` CPU generator; `J = sum_h plan_discount^h * rewards[:,h] + plan_discount^plan_horizon * V(z_final) + plan_first_q_weight * q_blend[0, seq[:,0]]` (last term only if weight != 0). Refit `probs = 0.95*elite_freq + 0.05/A` on `plan_elites` top sequences. Track `best_seq_overall` / `best_J_overall` from evaluated `seq` each iteration and return `int(best_seq_overall[0])`. Evaluation snapshots seed `rng_cem` to fixed `12345`.
- Exploration: if `not eval_mode` and `torch.rand((), generator=rng_eps) < eps_random`, return uniform random action from `rng_eps`. Separate `rng_cem` and `rng_tidy` generators guarantee planning/tidy draws never shift `rng_eps`.

### `GAR1` canonical API

`GAR1(cfg: dict, action_dim: int, device: str = "cuda", seed: int = 0, shared_warmup=None)`.

- Validation (`ValueError` via `validate_config`): `model.use_rulebook == False` requires `policy.force_beta == 1.0` and `referee.use_surprise_plasticity == False`.
- `act(obs_rgb_uint8) -> int`: asserts `not has_pending` (except auto-clear after `end_episode`), computes `gray`, frozen `f_tilde` (during warm-up unstandardized placeholder not used for learning), `z_t`, `k_t`; chooses action (uniform warm-up action, pre-recorded shared action if `shared_warmup` set, or policy). If `lens_frozen and model.use_rulebook`, computes **pre-update** `z_pred_hat, lev_t = model.predict_single(a_t, z_t)` and pre-update `d1_t = memory.query_batch(k_t[None], ...)[1][0]`; if `model.use_rulebook=False`, `z_pred_hat=zeros_like(z_t)`, `lev_t=0.0`. Stores `pending` dict and sets `has_pending=True`. Never mutates learned weights, Q, memory arrays, referee state/counters, noise EMAs, `prev_f_tilde`, or trace fields.
- `observe(reward, next_obs_rgb_uint8, terminated, truncated) -> None`: asserts `has_pending`; computes `f_tilde_next` and `z_next` (using `pending.f_tilde_t`); ingests warm-up record or freezes at 2,000; or, when `lens_frozen and not eval_mode`: computes pre-update referee step from `pending.z_pred_hat`, `pending.lev_t`, `pending.d1_t` and current `decision_step`/`memory.size`, applies model `rls_update` (with `lambda_rls_eff`) and `lstd_update` (with `float(terminated)`), computes `v_next_max` from current `q_blend` (`[0].max`), applies `memory.learn_transition` (`alpha_mem_eff`), runs Quiet Tidy-Up if triggered, calls `referee.on_episode_end()` on episode end. Updates short-term traces (`prev_f_tilde`, `h_fast`, `h_slow` as above, reset on `terminated or truncated`), clears `has_pending=False`, increments `decision_count` (`decision_step` counter) and appends compact scalar telemetry (`last_telemetry` dict + bounded counters; runner reads `agent.last_telemetry`). In `eval_mode(True)` updates only trace fields, clears pending, increments `eval_decision_count` (does not touch training counters/books/memory/referee/lens).
- `end_episode() -> None`: clears `has_pending`, resets `prev_f_tilde=None, h_fast=h_slow=0`, calls `referee.on_episode_end()` only when not eval snapshot (on snapshot resets traces and episode eval counter only). Long-term books and referee EMAs untouched.
- `eval_mode(flag: bool)` toggles evaluation mode (`self._eval_mode`, exposed via `is_eval_mode`).
- `snapshot_for_eval() -> GAR1`: deep tensor copy (fresh instance + `load_state_dict`), `eval_mode(True)`, `has_pending=False`, traces reset, `rng_cem` seeded `12345`.
- `state_dict() / load_state_dict(sd)`: nested dict/list/tuple/tensor/primitive/`None` only; loadable via `torch.save` + `torch.load(..., weights_only=True)`. Covers all preallocated tensors, `size`, `evicted_visits`, `total_writes`, lens tensors/frozen flag/warm-up buffers/records, Rule Book tensors/counters, referee fields, traces, `pending`, all RNG `get_state()` tensors, config, `action_dim`, `decision_count`, eval counters. `load_state_dict` copies into existing preallocated tensors with `copy_` (preserving `data_ptr`).

## Config switches summary (`configs/gar1_default.yaml`)

- `lens`: `image_size=64`, `patch_size=8`, `stride=4`, `n_static=8`, `n_dyn=8`, `warmup_steps=2000`, `freeze_clip=5.0`, `use_ctrl_filters=false`, `use_rhythm_traces=false`, `use_cycle_tags=false`, `cycle_tag_scale=0.1`.
- `memory`: `max_notes=20000`, `k_neighbors=10`, `sigma_k=0.15`, `gamma=0.95`, `alpha_steady=0.1`, `alpha_surprise=0.3`, `merge_dist=0.002`, `use_recency_weight=false` (reserved schema field; default False, no recency weighting in given equations), `recency_tau=20000`.
- `model`: `use_rulebook=true`, `rls_lambda_steady=0.999`, `rls_lambda_surprise=0.995`, `rls_ridge_init=1.0`, `lstd_gamma=0.95`, `lstd_lambda=0.999`, `lstd_ridge=1.0`, `lstd_solve_every=50`, `use_rff_lift=false`, `use_cov_inflate=false`, `cov_inflate_q=0.0`.
- `referee`: all fields in default YAML exactly as Section 4 (`use_surprise_plasticity=true`, `use_chapter_tags=false`, `use_consolidation=true`, `confidence_gate_in_referee=true`, etc.).
- `policy`: `use_memory=true`, `use_trust_blend=true`, `force_beta=null`, `beta_fixed=0.5`, `tau_close=0.1`, `use_agreement_trust=false`, `tau_agree=1.0`, `use_planning=false`, `plan_n=64`, `plan_horizon=8`, `plan_iters=2`, `plan_elites=8`, `plan_discount=0.95`, `plan_first_q_weight=0.0`, `use_count_bonus=true`, `count_bonus_eta=0.05`, `sigma_visit=0.1`, `eps_random=0.05`, `chapter_bonus=0.25`.
- `env`, `eval`, `experiment` fields per default YAML; runner sets `env.frame_skip` to 4 (Pong/Mario) or 1 (Maze) unless explicitly overridden on CLI and logs resolved config.
