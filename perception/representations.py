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
