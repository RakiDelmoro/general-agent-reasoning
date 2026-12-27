import torch
from gar.core.model import RuleBook


def test_lstd_recovers_small_mdp_values():
    torch.manual_seed(7)
    n_states = 6
    d_z = 5
    gamma = 0.95
    raw_p = torch.rand(n_states, n_states) + 0.2
    trans = raw_p / raw_p.sum(dim=1, keepdim=True)
    rewards = torch.rand(n_states)
    f6 = torch.randn(n_states, d_z)
    eye_like = torch.cat([f6, torch.ones(n_states, 1)], dim=1)
    assert abs(torch.linalg.det(eye_like).item()) > 1e-4

    # Stationary distribution.
    pi = torch.ones(n_states) / n_states
    for _ in range(500):
        pi = pi @ trans

    cfg = {
        "use_rulebook": True,
        "rls_ridge_init": 1.0,
        "lstd_gamma": gamma,
        "lstd_lambda": 1.0,
        "lstd_ridge": 1e-5,
        "lstd_solve_every": 50,
        "use_rff_lift": False,
    }
    model = RuleBook(cfg, action_dim=2, d_z=d_z, device="cpu")
    true_v = torch.linalg.solve(torch.eye(n_states) - gamma * trans, rewards)

    s = torch.multinomial(pi, 1).item()
    for step in range(20000):
        s_next = torch.multinomial(trans[s], 1).item()
        model.lstd_update(f6[s], f6[s_next], rewards[s], 0.0)
        s = s_next
    model._solve_lstd()

    v_pred = model.V_batch(f6)
    rel_l2 = torch.norm(v_pred - true_v) / torch.norm(true_v)
    assert rel_l2.item() < 0.05, f"rel L2 {rel_l2.item()} pred={v_pred} true={true_v}"
