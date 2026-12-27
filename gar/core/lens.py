"""Sensory Lens: fixed outer adapter, closed-form filter freeze, and pure builders."""
from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as Fnn

from gar.core.adapters import rgb_to_gray


def _hash_tensor(h: hashlib._Hash, t: torch.Tensor | None) -> None:
    if t is None:
        h.update(b"None")
        return
    arr = t.detach().cpu().contiguous().numpy()
    h.update(str(arr.shape).encode())
    h.update(str(arr.dtype).encode())
    h.update(arr.tobytes())


def _generalized_eigh_rows(a: torch.Tensor, b_spd: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Generalized symmetric eigenproblem A v = lambda B v via Cholesky whitening (B = L L^T).

    Equivalent to scipy.linalg.eigh(a, b_spd): C = L^-1 A L^-T, eigh(C), v = L^-T w.
    Returns (eigenvalues ascending, eigenvectors V as columns).
    """
    chol = torch.linalg.cholesky(b_spd)
    l_inv = torch.linalg.inv(chol)
    c = l_inv @ a @ l_inv.T
    c = 0.5 * (c + c.T)
    vals, vecs_c = torch.linalg.eigh(c)
    vecs = l_inv.T @ vecs_c
    norms = torch.linalg.vector_norm(vecs, dim=0, keepdim=True).clamp_min(1e-12)
    return vals, vecs / norms


class SensoryLens:
    """Closed-form patch filter bank frozen once at warm-up completion."""

    def __init__(self, lens_cfg: dict[str, Any], action_dim: int, device: str = "cuda"):
        self.cfg = dict(lens_cfg)
        self.action_dim = int(action_dim)
        self.device = torch.device(device)
        self.image_size = int(lens_cfg["image_size"])
        self.patch_size = int(lens_cfg["patch_size"])
        self.stride = int(lens_cfg["stride"])
        self.n_static = int(lens_cfg["n_static"])
        self.n_dyn = int(lens_cfg["n_dyn"])
        self.use_ctrl_filters = bool(lens_cfg["use_ctrl_filters"])
        self.n_filters = self.n_static + self.n_dyn + (8 if self.use_ctrl_filters else 0)
        self.n_patches_side = (self.image_size - self.patch_size) // self.stride + 1
        self.n_patches = self.n_patches_side * self.n_patches_side
        self.d_f = 16 * self.n_filters  # 4x4 spatial pooling per filter
        self.d_z = 2 * self.d_f
        self.use_rhythm_traces = bool(lens_cfg["use_rhythm_traces"])
        self.use_cycle_tags = bool(lens_cfg["use_cycle_tags"])
        self.cycle_tag_scale = float(lens_cfg["cycle_tag_scale"])
        self.freeze_clip = float(lens_cfg["freeze_clip"])
        self.d_k = (
            self.d_z
            + (2 * self.d_f if self.use_rhythm_traces else 0)
            + (12 if self.use_cycle_tags else 0)
        )
        self.F: torch.Tensor | None = None
        self.mu_f: torch.Tensor | None = None
        self.sigma_f: torch.Tensor | None = None
        self.lens_frozen = False
        self._cached_sha256: str | None = None

    @torch.no_grad()
    def _patches_batch(self, gray: torch.Tensor) -> torch.Tensor:
        # gray: [B, 64, 64] -> p_hat: [B, 225, 64]
        p = gray.unfold(1, self.patch_size, self.stride).unfold(2, self.patch_size, self.stride)
        p = p.reshape(gray.shape[0], self.n_patches, self.patch_size * self.patch_size)
        mean_p = p.mean(dim=-1, keepdim=True)
        std_p = p.std(dim=-1, unbiased=False, keepdim=True)
        return (p - mean_p) / (std_p + 0.1)

    @torch.no_grad()
    def patch_contrast_norm(self, gray: torch.Tensor) -> torch.Tensor:
        if gray.dim() == 2:
            return self._patches_batch(gray.unsqueeze(0))[0]
        return self._patches_batch(gray)

    def _as_gray_float(self, img: np.ndarray | torch.Tensor) -> torch.Tensor:
        if isinstance(img, np.ndarray):
            if img.ndim == 3 and img.shape[-1] == 3:
                return rgb_to_gray(img, self.device)
            if img.dtype == np.uint8 and img.ndim == 2 and img.shape == (self.image_size, self.image_size):
                return torch.as_tensor(img, device=self.device, dtype=torch.float32) / 255.0
            return rgb_to_gray(img, self.device)
        t = img.to(device=self.device)
        if t.dim() == 3 and t.shape[-1] == 3:
            return rgb_to_gray(t, self.device)
        if t.dtype == torch.uint8:
            return t.float() / 255.0
        return t.float()

    @torch.no_grad()
    def pool_f_vec_from_phat(self, p_hat: torch.Tensor) -> torch.Tensor:
        # p_hat: [B, 225, 64] or [225, 64]
        squeeze = p_hat.dim() == 2
        if squeeze:
            p_hat = p_hat.unsqueeze(0)
        resp = torch.einsum("fd,bnd->bfn", self.F, p_hat)
        resp = resp.view(resp.shape[0], self.n_filters, self.n_patches_side, self.n_patches_side)
        f_vec = Fnn.adaptive_avg_pool2d(resp, (4, 4)).flatten(1)
        return f_vec[0] if squeeze else f_vec

    @torch.no_grad()
    def f_tilde(self, img: np.ndarray | torch.Tensor) -> torch.Tensor:
        if not self.lens_frozen:
            raise RuntimeError("SensoryLens.f_tilde called before lens freeze")
        gray = self._as_gray_float(img)
        f_vec = self.pool_f_vec_from_phat(self.patch_contrast_norm(gray))
        return torch.clamp((f_vec - self.mu_f) / (self.sigma_f + 1e-4), -self.freeze_clip, self.freeze_clip)

    def build_z(self, f_tilde_t: torch.Tensor, f_tilde_prev: torch.Tensor | None) -> torch.Tensor:
        df = torch.zeros_like(f_tilde_t) if f_tilde_prev is None else (f_tilde_t - f_tilde_prev)
        return torch.cat((f_tilde_t, df), dim=0)

    def build_key(
        self,
        z_t: torch.Tensor,
        f_tilde_t: torch.Tensor,
        h_fast_cur: torch.Tensor,
        h_slow_cur: torch.Tensor,
    ) -> torch.Tensor:
        parts = [z_t]
        if self.use_rhythm_traces:
            parts.append(0.5 * torch.cat((h_fast_cur, h_slow_cur), dim=0))
        if self.use_cycle_tags:
            sig = int(round(1e4 * float(f_tilde_t.sum().item())))
            cyc: list[float] = []
            for m in (2, 4, 3, 9, 5, 25):
                phase = (sig % m) / float(m)
                cyc.append(self.cycle_tag_scale * math.cos(2.0 * math.pi * phase))
                cyc.append(self.cycle_tag_scale * math.sin(2.0 * math.pi * phase))
            parts.append(torch.tensor(cyc, dtype=z_t.dtype, device=z_t.device))
        k_raw = torch.cat(parts, dim=0) if len(parts) > 1 else z_t
        return k_raw / (torch.linalg.vector_norm(k_raw) + 1e-12)

    @torch.no_grad()
    def freeze_from_grays(self, gray_records: list[tuple]) -> "SensoryLens":
        """Compute closed-form filters and pooled-feature statistics from warm-up records.

        Each record: (gray_u8_t [64,64], a, r, gray_u8_next [64,64], term, trunc).
        """
        if self.lens_frozen:
            raise RuntimeError("Lens is already frozen and cannot be re-frozen")
        n_rec = len(gray_records)
        if n_rec == 0:
            raise ValueError("Cannot freeze lens on zero warm-up records")

        s_0 = torch.zeros((64, 64), device=self.device, dtype=torch.float32)
        s_delta = torch.zeros((64, 64), device=self.device, dtype=torch.float32)
        c_du = torch.zeros((64, self.action_dim), device=self.device, dtype=torch.float32)
        m_uu = torch.zeros((self.action_dim, self.action_dim), device=self.device, dtype=torch.float32)
        count_0 = 0
        count_delta = 0
        batch_size = 64

        for start in range(0, n_rec, batch_size):
            chunk = gray_records[start : start + batch_size]
            g0 = torch.stack([
                torch.as_tensor(c[0], dtype=torch.uint8).to(self.device) for c in chunk
            ]).float() / 255.0
            g1 = torch.stack([
                torch.as_tensor(c[3], dtype=torch.uint8).to(self.device) for c in chunk
            ]).float() / 255.0
            p0 = self._patches_batch(g0)
            p1 = self._patches_batch(g1)
            flat0 = p0.reshape(-1, 64)
            s_0.addmm_(flat0.T, flat0)
            count_0 += flat0.shape[0]

            valid = torch.tensor(
                [not (bool(c[4]) or bool(c[5])) for c in chunk],
                device=self.device, dtype=torch.bool,
            )
            if valid.any():
                dp = (p1 - p0)[valid]  # [Nv, 225, 64]
                nv = dp.shape[0]
                dp_flat = dp.reshape(-1, 64)
                s_delta.addmm_(dp_flat.T, dp_flat)
                count_delta += dp_flat.shape[0]
                if self.use_ctrl_filters:
                    a_idx = torch.tensor([int(c[1]) for c, v in zip(chunk, valid.tolist()) if v],
                                         device=self.device, dtype=torch.long)
                    onehot = torch.nn.functional.one_hot(a_idx, self.action_dim).float()
                    # Sum over patches of dp_p outer u_a = (sum_p dp_p) outer u_a.
                    c_du.addmm_(dp.sum(dim=1).T, onehot)
                    # Sum over patches of u_a outer u_a = n_patches * (u_a outer u_a) per step.
                    m_uu.addmm_(onehot.T, onehot, beta=1.0, alpha=float(self.n_patches))

        m_0 = s_0 / float(count_0)
        m_delta = s_delta / float(max(count_delta, 1))
        eye64 = torch.eye(64, device=self.device, dtype=torch.float32)

        _, vecs0 = torch.linalg.eigh(m_0)
        f_static = vecs0.flip(1)[:, : self.n_static].T.contiguous()

        eps = max(0.01 * float(torch.trace(m_0).item()) / 64.0, 1e-8)
        _, vecs_dyn = _generalized_eigh_rows(m_delta, m_0 + eps * eye64)
        f_dyn = vecs_dyn.flip(1)[:, : self.n_dyn].T.contiguous()

        rows = [f_static, f_dyn]
        if self.use_ctrl_filters:
            if count_delta > 0:
                c_du_mean = c_du / float(count_delta)
                m_uu_mean = m_uu / float(count_delta)
            else:
                c_du_mean = c_du
                m_uu_mean = torch.eye(self.action_dim, device=self.device)
            eps_u = max(1e-4 * float(torch.trace(m_uu_mean).item()) / self.action_dim, 1e-8)
            eye_a = torch.eye(self.action_dim, device=self.device)
            x = c_du_mean @ torch.linalg.solve(m_uu_mean + eps_u * eye_a, c_du_mean.T)
            s_ctrl = 0.5 * (x + x.T)
            _, vecs_ctrl = _generalized_eigh_rows(s_ctrl, m_delta + eps * eye64)
            f_ctrl = vecs_ctrl.flip(1)[:, :8].T.contiguous()
            rows.append(f_ctrl)

        f_mat = torch.cat(rows, dim=0).clone().contiguous()
        peak_idx = f_mat.abs().argmax(dim=1)
        max_vals = f_mat[torch.arange(self.n_filters, device=self.device), peak_idx]
        signs = torch.where(max_vals >= 0, torch.ones_like(max_vals), -torch.ones_like(max_vals))
        f_mat = (f_mat * signs.unsqueeze(1)).clone().contiguous()

        self.F = f_mat
        vecs_all = []
        for start in range(0, n_rec, batch_size):
            chunk = gray_records[start : start + batch_size]
            for idx_in_rec in (0, 3):
                g = torch.stack([
                    torch.as_tensor(c[idx_in_rec], dtype=torch.uint8).to(self.device) for c in chunk
                ]).float() / 255.0
                vecs_all.append(self.pool_f_vec_from_phat(self._patches_batch(g)))
        all_f = torch.cat(vecs_all, dim=0)
        mu_f = all_f.mean(dim=0)
        sigma_f = all_f.std(dim=0, unbiased=False).clamp_min(1e-4)
        self.mu_f = mu_f.clone().contiguous()
        self.sigma_f = sigma_f.clone().contiguous()
        self.lens_frozen = True
        self._cached_sha256 = self.lens_sha256()
        return self

    def lens_sha256(self) -> str | None:
        if not self.lens_frozen:
            return None
        h = hashlib.sha256()
        _hash_tensor(h, self.F)
        _hash_tensor(h, self.mu_f)
        _hash_tensor(h, self.sigma_f)
        digest = h.hexdigest()
        self._cached_sha256 = digest
        return digest

    def state_dict(self) -> dict[str, Any]:
        return {
            "F": None if self.F is None else self.F.detach().clone(),
            "mu_f": None if self.mu_f is None else self.mu_f.detach().clone(),
            "sigma_f": None if self.sigma_f is None else self.sigma_f.detach().clone(),
            "lens_frozen": bool(self.lens_frozen),
            "lens_sha256": self._cached_sha256,
            "cfg": dict(self.cfg),
        }

    @torch.no_grad()
    def load_state_dict(self, sd: dict[str, Any]) -> None:
        for key in ("F", "mu_f", "sigma_f"):
            val = sd[key]
            cur = getattr(self, key)
            if val is None:
                setattr(self, key, None)
            elif cur is not None and cur.shape == val.shape:
                cur.copy_(val.to(self.device))
            else:
                setattr(self, key, val.detach().clone().to(self.device))
        self.lens_frozen = bool(sd["lens_frozen"])
        self._cached_sha256 = sd.get("lens_sha256")
        if self.lens_frozen and self._cached_sha256 is None:
            self._cached_sha256 = self.lens_sha256()


class FeatureTracker:
    """Short-term trace and frame-delta state for one stream (reset on episode end)."""

    def __init__(self, lens: SensoryLens):
        self.lens = lens
        self.device = lens.device
        self.reset_traces()

    def reset_traces(self) -> None:
        self.prev_f_tilde: torch.Tensor | None = None
        self.h_fast = torch.zeros(self.lens.d_f, device=self.device, dtype=torch.float32)
        self.h_slow = torch.zeros(self.lens.d_f, device=self.device, dtype=torch.float32)

    @torch.no_grad()
    def encode(self, gray_rgb_or_gray: np.ndarray | torch.Tensor) -> dict[str, torch.Tensor]:
        f_t = self.lens.f_tilde(gray_rgb_or_gray)
        hf_t = 0.5 * self.h_fast + 0.5 * f_t
        hs_t = 0.9 * self.h_slow + 0.1 * f_t
        z_t = self.lens.build_z(f_t, self.prev_f_tilde)
        k_t = self.lens.build_key(z_t, f_t, hf_t, hs_t)
        return {"f_tilde": f_t, "z": z_t, "k": k_t, "hf_t": hf_t, "hs_t": hs_t}

    @torch.no_grad()
    def encode_next(self, enc: dict[str, torch.Tensor], next_rgb_or_gray: np.ndarray | torch.Tensor) -> dict[str, torch.Tensor]:
        f_next = self.lens.f_tilde(next_rgb_or_gray)
        z_next = self.lens.build_z(f_next, enc["f_tilde"])
        hf_next = 0.5 * enc["hf_t"] + 0.5 * f_next
        hs_next = 0.9 * enc["hs_t"] + 0.1 * f_next
        k_next = self.lens.build_key(z_next, f_next, hf_next, hs_next)
        return {"f_next": f_next, "z_next": z_next, "k_next": k_next, "hf_next": hf_next, "hs_next": hs_next}

    @torch.no_grad()
    def advance(self, f_tilde_next: torch.Tensor, hf_t: torch.Tensor, hs_t: torch.Tensor,
                terminated: bool, truncated: bool) -> None:
        if terminated or truncated:
            self.reset_traces()
        else:
            self.prev_f_tilde = f_tilde_next.clone()
            self.h_fast = hf_t.clone()
            self.h_slow = hs_t.clone()
