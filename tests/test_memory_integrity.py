import torch
from gar.core.memory import EpisodicMemory

CFG = {
    "max_notes": 20000,
    "k_neighbors": 10,
    "sigma_k": 0.15,
    "gamma": 0.95,
    "alpha_steady": 0.1,
    "alpha_surprise": 0.3,
    "merge_dist": 0.002,
}


def _ptrs(mem):
    return {
        name: getattr(mem, name).data_ptr()
        for name in ("keys", "actions", "Q", "r_bar", "k_next", "z_next_feat", "p_done", "n", "last_t", "chapter")
    }


def _rand_unit(n, d, gen):
    v = torch.randn(n, d, generator=gen)
    return v / v.norm(dim=1, keepdim=True)


def test_50k_writes_capacity_lru_and_ptr_invariance():
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(1)
    mem = EpisodicMemory(CFG, action_dim=4, d_k=64, d_z=32, device="cpu")
    ptrs = _ptrs(mem)
    ks = _rand_unit(50000, 64, gen)
    for i in range(50000):
        a = i % 4
        mem.learn_transition(ks[i], a, float(i % 7) * 0.1, torch.randn(32, generator=gen),
                             ks[i], 0.0, 0.0, 0.1, i)
    assert mem.size <= 20000
    assert mem.total_writes == 50000
    assert int(mem.n[:mem.size].sum().item()) + mem.evicted_visits == 50000
    assert _ptrs(mem) == ptrs


def test_exact_self_retrieval_and_query_kernel_values():
    gen = torch.Generator().manual_seed(2)
    cfg = dict(CFG, merge_dist=1e-9)
    mem = EpisodicMemory(cfg, action_dim=4, d_k=128, d_z=16, device="cpu")
    ks = _rand_unit(20000, 128, gen)
    zs = torch.randn(20000, 16, generator=gen)
    for i in range(20000):
        mem.learn_transition(ks[i], i % 4, float(i % 13), zs[i], ks[i], 0.0, 0.0, 0.1, i)
    assert mem.size == 20000
    q_mem, d1, std_q, covered = mem.query_batch(ks[:500], use_chapter_tags=False)
    assert covered.all()
    assert torch.all(d1 < 1e-5)
    assert torch.isfinite(q_mem).all() and torch.isfinite(std_q).all()

    hits = 0
    for j in range(500):
        a = j % 4
        idx_a = torch.nonzero(mem.actions[:mem.size] == a).squeeze(1)
        d = 1.0 - mem.keys[idx_a] @ mem.keys[j]
        vals, pos = torch.topk(d, min(10, idx_a.numel()), largest=False)
        top_ids = idx_a[pos]
        if int(j) in top_ids.tolist():
            hits += 1
        # Independently verify q_mem[0, a] equals kernel-weighted mean of top-k values.
        q_expected = (torch.exp(-(vals ** 2) / (2 * mem.sigma_k ** 2)) * mem.Q[top_ids]).sum() / (
            torch.exp(-(vals ** 2) / (2 * mem.sigma_k ** 2)).sum() + 1e-8
        )
        assert abs(q_mem[j, a].item() - q_expected.item()) < 1e-5
    assert hits / 500 >= 0.995


def test_noisy_query_retrieval():
    gen = torch.Generator().manual_seed(3)
    mem = EpisodicMemory(CFG, action_dim=4, d_k=128, device="cpu")
    base = _rand_unit(200, 128, gen)
    for i in range(200):
        mem.learn_transition(base[i], i % 4, float(i), torch.randn(128, generator=gen), base[i], 0.0, 0.0, 0.1, i)
    sigma = (1.0 / 0.98 ** 2 - 1.0) ** 0.5
    hits = 0
    trials = 400
    for t in range(trials):
        j = t % 200
        noisy = base[j] + sigma * torch.randn(128, generator=gen)
        noisy = noisy / noisy.norm()
        q_mem, _, _, covered = mem.query_batch(noisy.unsqueeze(0))
        a = j % 4
        assert covered[0, a]
        idx_a = torch.nonzero(mem.actions[:mem.size] == a).squeeze(1)
        d = 1.0 - mem.keys[idx_a] @ noisy
        _, pos = torch.topk(d, min(10, idx_a.numel()), largest=False)
        if j in idx_a[pos].tolist():
            hits += 1
    assert hits / trials >= 0.99


def test_consolidate_merge_conserves_visits_and_q_convexity():
    gen = torch.Generator().manual_seed(4)
    cfg = dict(CFG, merge_dist=1e-9)
    mem = EpisodicMemory(cfg, action_dim=4, d_k=128, d_z=32, device="cpu")
    centers = _rand_unit(1000, 128, gen)
    ks = []
    for c in range(1000):
        pts = centers[c].unsqueeze(0) + 0.001 * torch.randn(10, 128, generator=gen)
        pts = pts / pts.norm(dim=1, keepdim=True)
        ks.append(pts)
    ks = torch.cat(ks, dim=0)
    for i in range(10000):
        a = (i // 10) % 4
        mem.learn_transition(ks[i], a, float(i % 11) * 0.2, torch.randn(32, generator=gen),
                             ks[i], 0.0, 0.0, 0.2, i)
    size_before = mem.size
    n_sum_before = int(mem.n[:size_before].sum().item())
    q_min, q_max = float(mem.Q[:size_before].min()), float(mem.Q[:size_before].max())
    ptrs = _ptrs(mem)
    merged = mem.consolidate_merge(merge_dist=0.002)
    assert size_before - mem.size >= 3000
    assert merged == size_before - mem.size
    assert int(mem.n[:mem.size].sum().item()) == n_sum_before
    assert _ptrs(mem) == ptrs
    assert torch.isfinite(mem.Q[:mem.size]).all()
    assert torch.isfinite(mem.z_next_feat[:mem.size]).all()
    assert torch.all(mem.Q[:mem.size] >= q_min - 1e-5)
    assert torch.all(mem.Q[:mem.size] <= q_max + 1e-5)
