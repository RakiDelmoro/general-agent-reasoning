"""Perception encoders for P1.1 (Method A raw pixels, Method B existing GAR Sensory Lens).

Pure functions of observation pixels and optional past observation history.
Never imports game packages, simulator wrappers, or evaluation target files.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn.functional as Fnn
import yaml

from gar.core.adapters import rgb_to_gray
from gar.core.lens import SensoryLens
from perception.interface import PerceptionOutput, validate_history, validate_rgb_observation

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LENS_YAML = REPO_ROOT / "configs" / "gar1_default.yaml"


def load_default_lens_cfg() -> dict[str, Any]:
    with open(DEFAULT_LENS_YAML, "r", encoding="utf-8") as f:
        full_cfg = yaml.safe_load(f)
    return dict(full_cfg["lens"])


class RawPixelsEncoder:
    """Method A: fixed grayscale + average-pooled downsampled pixels, zero learned parameters."""

    def __init__(self, variant: str = "A_16", device: str = "cuda"):
        dims = {"A_16": 4, "A_32": 2}
        if variant not in dims:
            raise ValueError(f"Unknown RawPixels variant {variant!r}; expected one of {sorted(dims)}")
        self.variant = variant
        self.pool_kernel = dims[variant]
        self.state_dim = (64 // self.pool_kernel) ** 2
        self.device = torch.device(device)

    def encode_tensor(self, rgb_u8: torch.Tensor) -> torch.Tensor:
        """Batched encode: uint8 tensor (B,64,64,3) on self.device -> float32 (B,state_dim)."""
        if rgb_u8.dtype != torch.uint8 or rgb_u8.ndim != 4 or rgb_u8.shape[1:] != (64, 64, 3):
            raise ValueError(f"Expected uint8 tensor (B,64,64,3), got {rgb_u8.dtype} {tuple(rgb_u8.shape)}")
        gray = rgb_to_gray(rgb_u8, self.device)  # (B,64,64) float32 in [0,1]
        pooled = Fnn.avg_pool2d(gray.unsqueeze(1), kernel_size=self.pool_kernel, stride=self.pool_kernel)
        return pooled.flatten(1).to(dtype=torch.float32).contiguous()

    @torch.no_grad()
    def process(self, observation: np.ndarray, history=None) -> PerceptionOutput:
        arr = validate_rgb_observation(observation)
        t = torch.as_tensor(arr, device=self.device).unsqueeze(0)
        state = self.encode_tensor(t)[0].cpu().numpy()
        return PerceptionOutput(
            state=state,
            metadata={
                "representation_method": self.variant,
                "feature_dimensions": self.state_dim,
                "uses_history": False,
            },
        )

    @torch.no_grad()
    def encode_episode(self, obs_episode: np.ndarray, batch_size: int = 512) -> np.ndarray:
        """Causal batch encoding of an episode's uint8 frames (T,64,64,3) -> (T,state_dim)."""
        arr = np.asarray(obs_episode)
        if arr.dtype != np.uint8 or arr.ndim != 4 or arr.shape[1:] != (64, 64, 3):
            raise ValueError(f"obs_episode must be uint8 (T,64,64,3), got {arr.dtype} {arr.shape}")
        out = np.empty((arr.shape[0], self.state_dim), dtype=np.float32)
        for s in range(0, arr.shape[0], batch_size):
            chunk = torch.as_tensor(arr[s : s + batch_size], device=self.device)
            out[s : s + batch_size] = self.encode_tensor(chunk).cpu().numpy()
        return out


class SensoryLensEncoder:
    """Method B: existing GAR Sensory Lens, filters frozen from explicit calibration transitions.

    Variants:
      B_f : pure single-frame pooled features `f_tilde` (256-d), no history.
      B_z : `[f_tilde_t, f_tilde_t - f_tilde_{t-1}]` via `lens.build_z` semantics (512-d, contains motion delta).
      B_k : unit-normalized `z_t` lookup key via `lens.build_key` semantics (512-d).
    """

    VALID_VARIANTS = ("B_f", "B_z", "B_k")

    def __init__(
        self,
        variant: str = "B_f",
        lens_cfg: dict[str, Any] | None = None,
        device: str = "cuda",
        action_dim: int = 4,
    ):
        if variant not in self.VALID_VARIANTS:
            raise ValueError(f"Unknown SensoryLensEncoder variant {variant!r}; expected {self.VALID_VARIANTS}")
        self.variant = variant
        self.lens_cfg = dict(lens_cfg) if lens_cfg is not None else load_default_lens_cfg()
        self.device = torch.device(device)
        self.lens = SensoryLens(self.lens_cfg, action_dim=action_dim, device=device)
        self.state_dim = self.lens.d_f if variant == "B_f" else self.lens.d_z

    @property
    def lens_frozen(self) -> bool:
        return bool(self.lens.lens_frozen)

    def lens_sha256(self) -> str:
        sha = self.lens.lens_sha256()
        if sha is None:
            raise RuntimeError("Lens not frozen")
        return sha

    def fit_on_transition_grays(
        self,
        gray_u8_t: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        gray_u8_next: np.ndarray,
        terminated: np.ndarray,
        truncated: np.ndarray,
        max_steps: int = 2000,
    ) -> "SensoryLensEncoder":
        """Fit stock SensoryLens via its exact freeze_from_grays on observation-derived grayscale arrays."""
        if self.lens_frozen:
            raise RuntimeError("Cannot refit an already frozen SensoryLensEncoder")
        n = min(int(max_steps), int(gray_u8_t.shape[0]))
        if n == 0:
            raise ValueError("Cannot fit lens on zero transitions")
        records = [
            (
                np.ascontiguousarray(gray_u8_t[i], dtype=np.uint8),
                int(actions[i]),
                float(rewards[i]),
                np.ascontiguousarray(gray_u8_next[i], dtype=np.uint8),
                bool(terminated[i]),
                bool(truncated[i]),
            )
            for i in range(n)
        ]
        self.lens.freeze_from_grays(records)
        return self

    @torch.no_grad()
    def _encode_f_batch(self, rgb_u8: torch.Tensor) -> torch.Tensor:
        # Explicit rgb_to_gray first: SensoryLens._as_gray_float only detects 3D HWC tensors for RGB conversion.
        gray_float = rgb_to_gray(rgb_u8, self.device)  # (B, 64, 64) float32 in [0, 1]
        ft = self.lens.f_tilde(gray_float)
        return ft

    @torch.no_grad()
    def encode_from_f_tilde(self, f_t: torch.Tensor, prev_f: torch.Tensor | None) -> torch.Tensor:
        """Build variant state from 1D or 2D f_tilde tensors and matching previous-frame f_tilde."""
        if self.variant == "B_f":
            return f_t
        if prev_f is None:
            df = torch.zeros_like(f_t)
        else:
            df = f_t - prev_f
        dim = 1 if f_t.dim() == 2 else 0
        z = torch.cat((f_t, df), dim=dim)
        if self.variant == "B_z":
            return z
        # B_k: default switches have no rhythm traces or cycle tags, so build_key(z, f, h_f, h_s) = z / (||z|| + 1e-12)
        if self.lens.use_rhythm_traces or self.lens.use_cycle_tags:
            raise ValueError("B_k batch helper configured for default lens switches (rhythm/cycle tags off)")
        return z / (torch.linalg.vector_norm(z, dim=-1, keepdim=True) + 1e-12)

    @torch.no_grad()
    def process(self, observation: np.ndarray, history=None) -> PerceptionOutput:
        arr = validate_rgb_observation(observation)
        frames = validate_history(history)
        cur = torch.as_tensor(arr, device=self.device)
        f_t = self.lens.f_tilde(cur)
        prev_f = None
        if self.variant != "B_f" and len(frames) > 0:
            prev_f = self.lens.f_tilde(torch.as_tensor(frames[-1], device=self.device))
        state = self.encode_from_f_tilde(f_t, prev_f).cpu().numpy().astype(np.float32, copy=False)
        return PerceptionOutput(
            state=state,
            metadata={
                "representation_method": self.variant,
                "feature_dimensions": int(self.state_dim),
                "uses_history": bool(self.variant != "B_f" and len(frames) > 0),
                "lens_sha256": self.lens_sha256(),
            },
        )

    @torch.no_grad()
    def encode_episode(self, obs_episode: np.ndarray, batch_size: int = 256) -> np.ndarray:
        """Causal batch encoding of a full episode's frames (T,64,64,3), resetting history at frame 0."""
        arr = np.asarray(obs_episode)
        if arr.dtype != np.uint8 or arr.ndim != 4 or arr.shape[1:] != (64, 64, 3):
            raise ValueError(f"obs_episode must be uint8 (T,64,64,3), got {arr.dtype} {arr.shape}")
        out = np.empty((arr.shape[0], self.state_dim), dtype=np.float32)
        prev_f: torch.Tensor | None = None
        for s in range(0, arr.shape[0], batch_size):
            chunk = torch.as_tensor(arr[s : s + batch_size], device=self.device)
            ft = self._encode_f_batch(chunk)
            for j in range(ft.shape[0]):
                if self.variant == "B_f":
                    out[s + j] = ft[j].cpu().numpy()
                else:
                    out[s + j] = self.encode_from_f_tilde(ft[j], prev_f).cpu().numpy()
                prev_f = ft[j]
        return out

    def state_dict(self) -> dict[str, Any]:
        return {
            "variant": self.variant,
            "lens_cfg": dict(self.lens_cfg),
            "lens": self.lens.state_dict(),
        }

    def load_state_dict(self, sd: dict[str, Any]) -> None:
        # All SensoryLensEncoder variants share the identical frozen lens weights; load lens state directly.
        self.lens.load_state_dict(sd["lens"])


class SpatialSensoryEncoder:
    """Method C (P1.2): frozen GAR filter bank with non-overlapping k×k spatial bins on unpooled responses.

    Single-frame encoder (no observation history, no action/reward/label input).
    Shares the exact frozen SensoryLens F with B_f; uses its own Train-fitted mu/sigma
    normalization and stock lens freeze_clip.
    """

    GRIDS = {"C_2x2": 2, "C_4x4_disjoint": 4, "C_8x8": 8}

    def __init__(self, variant: str, device: str = "cuda"):
        if variant not in self.GRIDS:
            raise ValueError(f"Unknown SpatialSensoryEncoder variant {variant!r}; expected {tuple(self.GRIDS)}")
        self.variant = variant
        self.k = int(self.GRIDS[variant])
        self.device = torch.device(device)
        base = SensoryLensEncoder("B_f", device=device)
        self.lens = base.lens
        self.lens_cfg = base.lens_cfg
        self.state_dim = int(16 * self.k * self.k)
        self.mu_c: torch.Tensor | None = None
        self.sigma_c: torch.Tensor | None = None
        self.normalization_fit_split: str | None = None
        # Precompute exact bin-mean weight matrix M of shape (k*k, 225): M[b, p] = 1/bin_size if patch p in bin b else 0.
        bins = self.bin_slices(self.k)
        m = torch.zeros((self.k * self.k, 225), dtype=torch.float32)
        row = 0
        for r0, r1 in bins:
            for c0, c1 in bins:
                cols_idx = [r * 15 + c for r in range(r0, r1) for c in range(c0, c1)]
                m[row, cols_idx] = 1.0 / float(len(cols_idx))
                row += 1
        self.register_mat = m.to(device=self.device)

    @property
    def lens_frozen(self) -> bool:
        return bool(self.lens.lens_frozen)

    def lens_sha256(self) -> str:
        sha = self.lens.lens_sha256()
        if sha is None:
            raise RuntimeError("Lens not frozen")
        return sha

    def fit_lens_on_transition_grays(
        self,
        gray_u8_t: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        gray_u8_next: np.ndarray,
        terminated: np.ndarray,
        truncated: np.ndarray,
        max_steps: int = 2000,
    ) -> "SpatialSensoryEncoder":
        if self.lens_frozen:
            raise RuntimeError("Cannot refit an already frozen SpatialSensoryEncoder")
        n = min(max_steps, int(gray_u8_t.shape[0]))
        records = [
            (
                np.ascontiguousarray(gray_u8_t[i], dtype=np.uint8),
                int(actions[i]),
                float(rewards[i]),
                np.ascontiguousarray(gray_u8_next[i], dtype=np.uint8),
                bool(terminated[i]),
                bool(truncated[i]),
            )
            for i in range(n)
        ]
        self.lens.freeze_from_grays(records)
        return self

    @staticmethod
    def bin_slices(k: int) -> list[tuple[int, int]]:
        edges = np.round(np.linspace(0.0, 15.0, k + 1)).astype(int)
        out = [(int(edges[i]), int(edges[i + 1])) for i in range(k)]
        if any(b <= a for a, b in out) or out[0][0] != 0 or out[-1][1] != 15:
            raise ValueError(f"Invalid non-overlapping partition for k={k}: {out}")
        return out

    @torch.no_grad()
    def unpooled_resp_from_gray(self, gray_float: torch.Tensor) -> torch.Tensor:
        """Exact unpooled filter response maps [B, n_filters, 15, 15] (identical formula to SensoryLens)."""
        if not self.lens_frozen:
            raise RuntimeError("SpatialSensoryEncoder used before lens freeze")
        p_hat = self.lens.patch_contrast_norm(gray_float)
        squeeze = p_hat.dim() == 2
        if squeeze:
            p_hat = p_hat.unsqueeze(0)
        resp = torch.einsum("fd,bnd->bfn", self.lens.F, p_hat)
        resp = resp.view(resp.shape[0], self.lens.n_filters, self.lens.n_patches_side, self.lens.n_patches_side)
        return resp[0] if squeeze else resp

    @torch.no_grad()
    def pooled_unnorm_from_resp(self, resp: torch.Tensor) -> torch.Tensor:
        """Equal-weight mean over each non-overlapping bin rectangle -> [B, 16*k*k]."""
        resp_flat = resp.flatten(2)  # [B, 16, 225]
        pooled = torch.matmul(resp_flat, self.register_mat.T.to(device=resp.device, dtype=resp.dtype))
        return pooled.flatten(1).contiguous()

    @torch.no_grad()
    def fit_normalization_on_episodes(self, obs_episodes: list[np.ndarray], batch_size: int = 512) -> "SpatialSensoryEncoder":
        """Compute exact population mean and std over Train-only observations (streaming float64 sums)."""
        if not self.lens_frozen:
            raise RuntimeError("Fit frozen lens before fitting normalization statistics")
        n_total = 0
        s1 = torch.zeros(self.state_dim, dtype=torch.float64, device=self.device)
        s2 = torch.zeros(self.state_dim, dtype=torch.float64, device=self.device)
        for ep in obs_episodes:
            for s in range(0, len(ep), batch_size):
                chunk = torch.as_tensor(ep[s : s + batch_size], device=self.device)
                gray = rgb_to_gray(chunk, self.device)
                resp = self.unpooled_resp_from_gray(gray)
                x = self.pooled_unnorm_from_resp(resp).to(dtype=torch.float64)
                n_total += int(x.shape[0])
                s1 += x.sum(dim=0)
                s2 += (x * x).sum(dim=0)
        if n_total == 0:
            raise ValueError("No training observations supplied for normalization fit")
        mean = s1 / n_total
        var = torch.clamp(s2 / n_total - mean * mean, min=0.0)
        self.mu_c = mean.to(dtype=torch.float32)
        self.sigma_c = var.sqrt().to(dtype=torch.float32)
        self.normalization_fit_split = "train"
        return self

    @torch.no_grad()
    def encode_gray_batch(self, gray_float: torch.Tensor) -> torch.Tensor:
        if self.mu_c is None or self.sigma_c is None:
            raise RuntimeError("Call fit_normalization_on_episodes (or load_state_dict) before encoding")
        resp = self.unpooled_resp_from_gray(gray_float)
        x = self.pooled_unnorm_from_resp(resp)
        z = torch.clamp((x - self.mu_c) / (self.sigma_c + 1e-4), -self.lens.freeze_clip, self.lens.freeze_clip)
        return z

    @torch.no_grad()
    def encode_tensor(self, rgb_u8: torch.Tensor) -> torch.Tensor:
        if rgb_u8.dim() != 4 or rgb_u8.shape[1:] != (64, 64, 3):
            raise ValueError(f"Expected uint8 tensor (B,64,64,3), got {tuple(rgb_u8.shape)}")
        return self.encode_gray_batch(rgb_to_gray(rgb_u8.to(device=self.device), self.device))

    @torch.no_grad()
    def process(self, observation: np.ndarray, history=None) -> PerceptionOutput:
        import time as _time
        arr = validate_rgb_observation(observation)
        t0 = _time.perf_counter()
        x = self.encode_tensor(torch.as_tensor(arr[None, ...], device=self.device))[0].cpu().numpy().astype(np.float32)
        dt_ms = (_time.perf_counter() - t0) * 1000.0
        return PerceptionOutput(
            state=x,
            metadata={
                "representation_method": self.variant,
                "feature_dimensions": int(self.state_dim),
                "uses_history": False,
                "lens_sha256": self.lens_sha256(),
                "processing_time_ms": float(dt_ms),
            },
        )

    @torch.no_grad()
    def encode_episode(self, obs_episode: np.ndarray, batch_size: int = 256) -> np.ndarray:
        arr = np.asarray(obs_episode)
        if arr.dtype != np.uint8 or arr.ndim != 4 or arr.shape[1:] != (64, 64, 3):
            raise ValueError(f"obs_episode must be uint8 (T,64,64,3), got {arr.dtype} {arr.shape}")
        out = np.empty((arr.shape[0], self.state_dim), dtype=np.float32)
        for s in range(0, arr.shape[0], batch_size):
            chunk = torch.as_tensor(arr[s : s + batch_size], device=self.device)
            out[s : s + chunk.shape[0]] = self.encode_tensor(chunk).cpu().numpy()
        return out

    def state_dict(self) -> dict[str, Any]:
        return {
            "variant": self.variant,
            "lens": self.lens.state_dict(),
            "mu_c": None if self.mu_c is None else self.mu_c.detach().cpu().clone(),
            "sigma_c": None if self.sigma_c is None else self.sigma_c.detach().cpu().clone(),
            "normalization_fit_split": self.normalization_fit_split,
        }

    def load_state_dict(self, sd: dict[str, Any]) -> None:
        self.lens.load_state_dict(sd["lens"])
        self.mu_c = sd["mu_c"].to(device=self.device, dtype=torch.float32).clone() if sd["mu_c"] is not None else None
        self.sigma_c = sd["sigma_c"].to(device=self.device, dtype=torch.float32).clone() if sd["sigma_c"] is not None else None
        self.normalization_fit_split = sd.get("normalization_fit_split")
