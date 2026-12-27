"""Fixed outer pixel adapter (raw RGB to float grayscale)."""
from __future__ import annotations

import numpy as np
import torch


@torch.no_grad()
def rgb_to_gray(rgb: np.ndarray | torch.Tensor, device: str | torch.device = "cuda") -> torch.Tensor:
    arr = rgb if isinstance(rgb, torch.Tensor) else np.asarray(rgb)
    if isinstance(arr, np.ndarray) and not arr.flags.writeable:
        arr = arr.copy()
    t = torch.as_tensor(arr, device=device)
    if t.dtype != torch.float32:
        t = t.float()
    r, g, b = t[..., 0], t[..., 1], t[..., 2]
    gray = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0
    return gray.to(dtype=torch.float32)


@torch.no_grad()
def gray_to_uint8(gray: torch.Tensor) -> torch.Tensor:
    return torch.clamp(torch.round(gray * 255.0), 0.0, 255.0).to(torch.uint8)
