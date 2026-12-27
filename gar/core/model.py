import math
import torch


class RuleBook:
    @torch.no_grad()
    def __init__(self, cfg_model: dict, action_dim: int, d_z: int, device: str = "cuda", freeze_clip: float = 5.0):
        self.device = torch.device(device)
        self.action_dim = int(action_dim)
        self.d_z = int(d_z)
        self.d_y = int(d_z) + 1
        self.use_rulebook = bool(cfg_model.get("use_rulebook", True))
        self.use_rff_lift = bool(cfg_model.get("use_rff_lift", False))
        self.d_phi = 2 * self.d_z + 1 if self.use_rff_lift else self.d_z + 1
        self.freeze_clip = float(freeze_clip)

        self.rls_ridge_init = float(cfg_model.get("rls_ridge_init", 1.0))
        self.lstd_gamma = float(cfg_model.get("lstd_gamma", 0.95))
        self.lstd_lambda = float(cfg_model.get("lstd_lambda", 0.999))
        self.lstd_ridge = float(cfg_model.get("lstd_ridge", 1.0))
        self.lstd_solve_every = int(cfg_model.get("lstd_solve_every", 50))

        if self.use_rff_lift:
            g = torch.Generator(device="cpu").manual_seed(123456)
            w = torch.randn(self.d_z, self.d_z, generator=g) / math.sqrt(self.d_z)
            self.W_rff = w.to(self.device)
            self.W_rff.requires_grad_(False)

        dev = self.device
        self.W = torch.zeros(self.action_dim, self.d_phi, self.d_y, device=dev)
        self.P = torch.eye(self.d_phi, device=dev).unsqueeze(0).repeat(self.action_dim, 1, 1) / self.rls_ridge_init
        self.A_lstd = self.lstd_ridge * torch.eye(self.d_phi, device=dev)
        self.b_lstd = torch.zeros(self.d_phi, device=dev)
        self.theta_V = torch.zeros(self.d_phi, device=dev)
        self.lstd_update_count = 0

    @torch.no_grad()
    def make_phi(self, z):
        squeeze = z.dim() == 1
        z2 = z.unsqueeze(0) if squeeze else z
        ones = torch.ones(z2.shape[0], 1, dtype=z2.dtype, device=z2.device)
        parts = [z2, ones]
        if self.use_rff_lift:
            parts.append(0.5 * torch.relu(z2 @ self.W_rff))
        phi = torch.cat(parts, dim=-1)
        return phi.squeeze(0) if squeeze else phi

    @torch.no_grad()
    def predict_single(self, a, z):
        phi = self.make_phi(z)
        y_hat = phi @ self.W[int(a)]
        lev = float((phi @ self.P[int(a)] @ phi).item())
        return y_hat[:self.d_z], y_hat[self.d_z], lev

    @torch.no_grad()
    def predict_batch(self, z_batch):
        phi = self.make_phi(z_batch)
        y = torch.einsum("bd,ade->bae", phi, self.W)
        return y[..., :self.d_z], y[..., self.d_z]

    @torch.no_grad()
    def rls_update(self, a, z, z_next, r, lambda_rls):
        if not self.use_rulebook:
            return
        a = int(a)
        lam = float(lambda_rls)
        phi = self.make_phi(z)
        zn = z_next if torch.is_tensor(z_next) else torch.as_tensor(z_next, device=self.device)
        rr = r if torch.is_tensor(r) else torch.tensor(r, dtype=phi.dtype, device=self.device)
        rr = rr.to(device=self.device, dtype=phi.dtype).reshape(())
        y_t = torch.cat([zn.to(device=self.device, dtype=phi.dtype).reshape(-1), rr.unsqueeze(0)])
        pa = self.P[a]
        u = pa @ phi
        gain = u / (lam + phi @ u)
        err_y = y_t - phi @ self.W[a]
        self.W[a] += torch.outer(gain, err_y)
        pn = (pa - torch.outer(gain, u)) / lam
        self.P[a] = 0.5 * (pn + pn.T)

    @torch.no_grad()
    def lstd_update(self, z, z_next, r, term_for_boot):
        if not self.use_rulebook:
            return
        phi_t = self.make_phi(z)
        phi_n = self.make_phi(z_next)
        td = float(term_for_boot.item()) if torch.is_tensor(term_for_boot) else float(term_for_boot)
        rr = r if torch.is_tensor(r) else torch.tensor(r, dtype=phi_t.dtype, device=self.device)
        rr = rr.to(device=self.device, dtype=phi_t.dtype).reshape(())
        self.A_lstd.mul_(self.lstd_lambda).add_(torch.outer(phi_t, phi_t - (1.0 - td) * self.lstd_gamma * phi_n))
        self.b_lstd.mul_(self.lstd_lambda).add_(rr * phi_t)
        self.lstd_update_count += 1
        if self.lstd_update_count % self.lstd_solve_every == 0:
            self._solve_lstd()

    @torch.no_grad()
    def _solve_lstd(self):
        try:
            self.theta_V.copy_(torch.linalg.solve(self.A_lstd, self.b_lstd))
        except torch.linalg.LinAlgError:
            eye = torch.eye(self.d_phi, device=self.device, dtype=self.A_lstd.dtype)
            self.theta_V.copy_(torch.linalg.solve(self.A_lstd + 1e-6 * eye, self.b_lstd))

    @torch.no_grad()
    def V_batch(self, z_batch):
        return self.make_phi(z_batch) @ self.theta_V

    @torch.no_grad()
    def q_rb_batch(self, z_batch, gamma=None):
        if not self.use_rulebook:
            return torch.zeros(z_batch.shape[0], self.action_dim, device=z_batch.device, dtype=z_batch.dtype)
        g = self.lstd_gamma if gamma is None else gamma
        z_hat, r_hat = self.predict_batch(z_batch)
        b = z_batch.shape[0]
        zc = torch.clamp(z_hat, -self.freeze_clip, self.freeze_clip).reshape(b * self.action_dim, self.d_z)
        v = self.V_batch(zc).reshape(b, self.action_dim)
        return r_hat + g * v

    @torch.no_grad()
    def rollout(self, z0, action_seq):
        n, h_len = action_seq.shape
        rewards = torch.zeros(n, h_len, device=self.device, dtype=z0.dtype)
        z = z0.clone()
        for h in range(h_len):
            phi = self.make_phi(z)
            wa = self.W[action_seq[:, h]]
            y = torch.einsum("nd,nde->ne", phi, wa)
            rewards[:, h] = y[:, self.d_z]
            z = torch.clamp(y[:, :self.d_z], -self.freeze_clip, self.freeze_clip)
        return rewards, z, self.V_batch(z)

    def state_dict(self):
        sd = {
            "W": self.W.clone(),
            "P": self.P.clone(),
            "A_lstd": self.A_lstd.clone(),
            "b_lstd": self.b_lstd.clone(),
            "theta_V": self.theta_V.clone(),
            "lstd_update_count": self.lstd_update_count,
        }
        if self.use_rff_lift:
            sd["W_rff"] = self.W_rff.clone()
        return sd

    @torch.no_grad()
    def load_state_dict(self, sd):
        for name in ("W", "P", "A_lstd", "b_lstd", "theta_V"):
            getattr(self, name).copy_(sd[name])
        self.lstd_update_count = int(sd["lstd_update_count"])
        if self.use_rff_lift and "W_rff" in sd:
            self.W_rff.copy_(sd["W_rff"])
