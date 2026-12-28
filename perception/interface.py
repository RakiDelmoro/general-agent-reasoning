"""Common perception interface for milestone P1 (pure functions of pixels and pixel history)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class PerceptionOutput:
    """Output of a perception encoder for one observation."""

    state: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.state, np.ndarray) or self.state.ndim != 1:
            raise ValueError("PerceptionOutput.state must be a 1-D numpy feature vector")
        if self.state.dtype != np.float32:
            raise ValueError(f"PerceptionOutput.state must be float32, got {self.state.dtype}")


def validate_rgb_observation(observation: np.ndarray) -> np.ndarray:
    """Validate a single agent-facing observation: uint8 array of shape (64, 64, 3)."""
    if not isinstance(observation, np.ndarray):
        raise ValueError(f"observation must be a numpy array, got {type(observation).__name__}")
    if observation.dtype != np.uint8:
        raise ValueError(f"observation must have dtype uint8, got {observation.dtype}")
    if observation.shape != (64, 64, 3):
        raise ValueError(f"observation must have shape (64, 64, 3), got {observation.shape}")
    return observation


def validate_history(history) -> list[np.ndarray]:
    """Validate optional observation history (sequence of uint8 (64,64,3) frames, oldest first)."""
    if history is None:
        return []
    if isinstance(history, np.ndarray) and history.ndim == 4:
        frames = [history[i] for i in range(history.shape[0])]
    elif isinstance(history, (list, tuple)):
        frames = list(history)
    else:
        raise ValueError(f"history must be a sequence of observations, got {type(history).__name__}")
    for frame in frames:
        validate_rgb_observation(frame)
    return frames
