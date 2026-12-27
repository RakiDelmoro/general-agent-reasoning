"""Gymnasium wrappers for reduced actions, hidden permutations, and raw pixel pipeline.

Imported only inside worker subprocesses (never by worker_client / worker_protocol).
"""

from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces

try:  # pragma: no cover - environment dependent
    import cv2
except Exception:  # pragma: no cover
    cv2 = None

from PIL import Image

_RESAMPLE = getattr(getattr(Image, "Resampling", Image), "BILINEAR")


def extract_scalars(info: dict | None) -> dict:
    """Extract plain Python scalar values (and strings like hashes) from an info dict."""
    out: dict = {}
    for k, v in (info or {}).items():
        if isinstance(v, (bool, int, float, str)):
            out[k] = v
        elif isinstance(v, np.generic):
            item = v.item()
            if isinstance(item, (bool, int, float, str)):
                out[k] = item
    return out


def resize_rgb(rgb, size: tuple[int, int] = (64, 64)) -> np.ndarray:
    arr = np.asarray(rgb)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.shape != (size[1], size[0], 3):
        if cv2 is not None:
            arr = cv2.resize(arr, (size[0], size[1]), interpolation=cv2.INTER_AREA)
        else:
            arr = np.asarray(Image.fromarray(arr).resize((size[0], size[1]), _RESAMPLE))
    return np.ascontiguousarray(arr, dtype=np.uint8)


def luminance_u8(rgb: np.ndarray) -> np.ndarray:
    f = rgb.astype(np.float32)
    lum = 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]
    return np.clip(np.rint(lum), 0, 255).astype(np.uint8)


def raw_to_rgb64(rgb: np.ndarray) -> np.ndarray:
    """Single resized RGB frame (64,64,3) uint8 without luminance max-pooling."""
    return resize_rgb(rgb, (64, 64))


class ReducedActionWrapper(gym.ActionWrapper):
    """Maps reduced discrete action index to a full action index via action_list."""

    def __init__(self, env, action_list):
        super().__init__(env)
        self.action_list = [int(a) for a in action_list]
        self.action_dim = len(self.action_list)
        self.action_space = spaces.Discrete(self.action_dim)

    def action(self, action):
        return self.action_list[int(action)]


class ActionPermutationWrapper(gym.ActionWrapper):
    """Permutes incoming reduced action indices: incoming a -> inner perm[a]."""

    def __init__(self, env, action_dim: int | None = None):
        super().__init__(env)
        dim = int(action_dim if action_dim is not None else env.action_space.n)
        self.perm = list(range(dim))
        self.action_space = spaces.Discrete(dim)

    def action(self, action):
        return int(self.perm[int(action)])

    def swap_indices(self, i: int, j: int) -> None:
        n = len(self.perm)
        if not (0 <= i < n and 0 <= j < n):
            raise IndexError(f"swap indices {(i, j)} out of range for action_dim={n}")
        self.perm[i], self.perm[j] = self.perm[j], self.perm[i]

    def reset_identity(self) -> None:
        self.perm = list(range(len(self.perm)))

    def set_perm(self, p) -> None:
        p_list = [int(x) for x in p]
        if sorted(p_list) != list(range(len(self.perm))):
            raise ValueError(f"invalid permutation {p_list} for action_dim={len(self.perm)}")
        self.perm = p_list


class FrameSkipWrapper(gym.Wrapper):
    """Outer wrapper executing frame_skip raw steps on an already permuted reduced env.

    Produces the 64x64x3 uint8 agent observation and exposes scorer raw-frame counters.
    """

    def __init__(self, env, frame_skip: int = 4, rgb_source: str = "obs"):
        super().__init__(env)
        self.frame_skip = int(frame_skip)
        if self.frame_skip < 1:
            raise ValueError(f"frame_skip must be >= 1, got {self.frame_skip}")
        if rgb_source not in ("obs", "render"):
            raise ValueError(f"rgb_source must be 'obs' or 'render', got {rgb_source!r}")
        self.rgb_source = rgb_source
        self.observation_space = spaces.Box(0, 255, shape=(64, 64, 3), dtype=np.uint8)
        self.raw_frames_total = 0
        self.episode_raw_frames = 0
        self.last_raw_frames = 0

    def _frame_from(self, obs) -> np.ndarray:
        if self.rgb_source == "render":
            src = self.env.render()
        else:
            src = obs
            if not isinstance(src, np.ndarray) or src.ndim != 3 or src.shape[-1] != 3:
                src = self.env.render()
        return raw_to_rgb64(src)

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        self.episode_raw_frames = 0
        self.last_raw_frames = 0
        rgb64 = self._frame_from(obs)
        out_info = extract_scalars(info)
        out_info["raw_frames_advanced"] = 0
        out_info["native_reward_sum"] = 0.0
        return rgb64, out_info

    def step(self, action):
        reward_sum = 0.0
        term = False
        trunc = False
        last_info: dict = {}
        frames: list[np.ndarray] = []
        n_exec = 0
        for _ in range(self.frame_skip):
            obs, r, t, tr, info = self.env.step(action)
            reward_sum += float(r)
            term = bool(t)
            trunc = bool(tr)
            last_info = info or {}
            frames.append(self._frame_from(obs))
            n_exec += 1
            if term or trunc:
                break

        self.raw_frames_total += n_exec
        self.episode_raw_frames += n_exec
        self.last_raw_frames = n_exec

        if self.frame_skip == 1:
            rgb64 = frames[-1]
        else:
            recent = frames[-2:]
            lums = [luminance_u8(f) for f in recent]
            pooled = np.maximum.reduce(lums)
            rgb64 = np.ascontiguousarray(np.stack([pooled, pooled, pooled], axis=-1), dtype=np.uint8)

        out_info = extract_scalars(last_info)
        out_info["raw_frames_advanced"] = int(n_exec)
        out_info["native_reward_sum"] = float(reward_sum)
        return rgb64, float(reward_sum), term, trunc, out_info
