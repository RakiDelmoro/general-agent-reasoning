import torch
from gar.core.model import RuleBook


def test_rls_matches_batch_information_form():
    torch.manual_seed(0)
    d_z = 11
    cfg = {
        "use_rulebook": True,
        "rls_ridge_init": 1.0,
        "lstd_gamma": 0.95,
        "lstd_lambda": 0.999,
        "lstd_ridge": 1.0,
        "lstd_solve_every": 50,
        "use_rff_lift": False,
    }
    model = RuleBook(cfg, action_dim=1, d_z=d_z, device="cpu")
    assert model.d_phi == 12
    lam = 0.99
    n = 600
    # Build random latent vectors so make_phi(z) produces known phi rows.
    zs = torch.randn(n, d_z)
    phis = model.make_phi(zs)
    ys = torch.randn(n, model.d_y)
    # y_t passed to rls_update is concat(z_next, [r]); here z_next is d_z and r scalar,
    # so generate random targets by supplying custom z_next and r from desired y components.
    lam_pow = torch.tensor([lam ** (n - i) for i in range(n)])
    p0_inv = torch.eye(model.d_phi) / cfg["rls_ridge_init"]
    p_n_inv = (lam ** n) * p0_inv
    b_n = torch.zeros(model.d_phi, model.d_y)
    for i in range(n):
        outer = torch.outer(phis[i], phis[i])
        p_n_inv = p_n_inv + lam_pow[i] * outer
        b_n = b_n + lam_pow[i] * torch.outer(phis[i], ys[i])
    w_ref = torch.linalg.solve(p_n_inv, b_n)

    for i in range(n):
        model.rls_update(0, zs[i], ys[i, :d_z], ys[i, d_z], lam)

    rel_err = torch.norm(model.W[0] - w_ref) / torch.norm(w_ref)
    assert rel_err.item() < 1e-4
    p_ref = torch.linalg.inv(p_n_inv)
    assert torch.allclose(model.P[0], p_ref, atol=1e-3, rtol=1e-3)
