"""Trust-blended value comparison, optional CEM rollouts, and exploration."""
from __future__ import annotations

from typing import Any

import torch


@torch.no_grad()
def blend_values(
    model: Any,
    memory: Any,
    policy_cfg: dict[str, Any],
    memory_gamma: float,
    z: torch.Tensor,
    k: torch.Tensor,
    current_chapter: int = 0,
    use_chapter_tags: bool = False,
    chapter_bonus: float = 0.25,
    return_details: bool = False,
):
    """Single value-blending function used in act, Bellman targets, and tidy sweeps."""
    q_mem, d1, std_q, covered = memory.query_batch(
        k, current_chapter, chapter_bonus, use_chapter_tags
    )
    if model.use_rulebook:
        q_rb = model.q_rb_batch(z, gamma=memory_gamma)
    else:
        q_rb = torch.zeros_like(q_mem)
    q_mem_eff = torch.where(covered, q_mem, q_rb)

    bsz = z.shape[0]
    if not policy_cfg["use_memory"]:
        beta = torch.zeros(bsz, device=z.device, dtype=z.dtype)
    elif policy_cfg.get("force_beta") is not None:
        beta = torch.full((bsz,), float(policy_cfg["force_beta"]), device=z.device, dtype=z.dtype)
    elif memory.size == 0:
        beta = torch.zeros(bsz, device=z.device, dtype=z.dtype)
    elif policy_cfg["use_trust_blend"]:
        tau_close = float(policy_cfg["tau_close"])
        beta = torch.exp(-((d1 / tau_close) ** 2))
        if policy_cfg["use_agreement_trust"]:
            cov_f = covered.to(z.dtype)
            mean_std = (std_q * cov_f).sum(dim=1) / cov_f.sum(dim=1).clamp_min(1.0)
            beta = beta * torch.exp(-mean_std / float(policy_cfg["tau_agree"]))
    else:
        beta = torch.full((bsz,), float(policy_cfg["beta_fixed"]), device=z.device, dtype=z.dtype)

    q_blend = beta.unsqueeze(1) * q_mem_eff + (1.0 - beta.unsqueeze(1)) * q_rb
    if return_details:
        return q_blend, beta, {"d1": d1, "std_q": std_q, "covered": covered, "q_rb": q_rb, "q_mem": q_mem}
    return q_blend, beta


@torch.no_grad()
def choose_action(
    q_blend_row: torch.Tensor,
    z_t: torch.Tensor,
    k_t: torch.Tensor,
    model: Any,
    memory: Any,
    policy_cfg: dict[str, Any],
    rng_eps: torch.Generator,
    rng_cem: torch.Generator,
    eval_mode: bool,
) -> int:
    action_dim = q_blend_row.shape[0]
    device = q_blend_row.device

    if not policy_cfg["use_planning"]:
        scores = q_blend_row.clone()
        if policy_cfg["use_count_bonus"] and not eval_mode and memory.size > 0:
            n_soft = memory.soft_visit_count_batch(k_t.unsqueeze(0), float(policy_cfg["sigma_visit"]))[0]
            scores = scores + float(policy_cfg["count_bonus_eta"]) / torch.sqrt(n_soft + 1.0)
        a_det = int(torch.argmax(scores).item())
    else:
        plan_horizon = int(policy_cfg["plan_horizon"])
        plan_n = int(policy_cfg["plan_n"])
        plan_iters = int(policy_cfg["plan_iters"])
        plan_elites = int(policy_cfg["plan_elites"])
        discount = float(policy_cfg["plan_discount"])
        first_w = float(policy_cfg["plan_first_q_weight"])
        probs = torch.full((plan_horizon, action_dim), 1.0 / action_dim, dtype=torch.float32)
        best_j = float("-inf")
        best_seq: torch.Tensor | None = None
        z0 = z_t.unsqueeze(0).expand(plan_n, -1).clone()
        for _ in range(plan_iters):
            cdf = probs.cumsum(dim=1).clamp(max=1.0)
            u = torch.rand((plan_n, plan_horizon), generator=rng_cem)
            seq_cpu = torch.empty((plan_n, plan_horizon), dtype=torch.long)
            for h in range(plan_horizon):
                seq_cpu[:, h] = torch.bucketize(u[:, h], cdf[h]).clamp(max=action_dim - 1)
            seq = seq_cpu.to(device)
            rewards, _, v_final = model.rollout(z0, seq)
            powers = torch.tensor([discount ** h for h in range(plan_horizon)], device=device, dtype=torch.float32)
            j_val = (rewards * powers.unsqueeze(0)).sum(dim=1) + (discount ** plan_horizon) * v_final
            if first_w != 0.0:
                j_val = j_val + first_w * q_blend_row[seq[:, 0]]
            iter_max, iter_idx = torch.max(j_val, dim=0)
            if float(iter_max.item()) > best_j:
                best_j = float(iter_max.item())
                best_seq = seq[int(iter_idx.item())].clone()
            _, elite_idx = torch.topk(j_val, min(plan_elites, plan_n))
            elite_seqs = seq[elite_idx]
            new_probs = torch.zeros_like(probs)
            for a in range(action_dim):
                new_probs[:, a] = (elite_seqs == a).float().mean(dim=0).cpu()
            probs = 0.95 * new_probs + 0.05 * (1.0 / action_dim)
        a_det = int(best_seq[0].item())

    if not eval_mode:
        if float(torch.rand((), generator=rng_eps).item()) < float(policy_cfg["eps_random"]):
            return int(torch.randint(0, action_dim, (1,), generator=rng_eps).item())
    return int(a_det)
