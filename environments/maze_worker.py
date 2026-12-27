"""MiniGrid maze worker environment factory (runs inside worker subprocess)."""

from __future__ import annotations

import hashlib

import numpy as np
import gymnasium as gym

from environments.common_wrappers import (
    ActionPermutationWrapper,
    FrameSkipWrapper,
    ReducedActionWrapper,
)


class _MazeScorerWrapper(gym.Wrapper):
    def __init__(self, env, layout_mode: str, fixed_layout_seed: int, base_seed: int):
        super().__init__(env)
        if layout_mode not in ("fixed", "random_per_episode"):
            raise ValueError(f"unsupported maze_layout_mode: {layout_mode!r}")
        self.layout_mode = layout_mode
        self.fixed_layout_seed = int(fixed_layout_seed)
        self.base_seed = int(base_seed)
        self._rng = np.random.Generator(np.random.PCG64(self.base_seed + 200000))

    def _grid_hash(self) -> str:
        encoded = self.env.unwrapped.grid.encode()
        return hashlib.sha256(np.asarray(encoded).tobytes()).hexdigest()

    def reset(self, *, seed=None, options=None):
        if self.layout_mode == "fixed":
            eff_seed = self.fixed_layout_seed
        else:
            if seed is not None:
                self._rng = np.random.Generator(np.random.PCG64(int(seed) + 200000))
            eff_seed = int(self._rng.integers(0, 2**31 - 1))
        obs, info = self.env.reset(seed=eff_seed, options=options)
        info["grid_hash"] = self._grid_hash()
        info["maze_layout_seed"] = int(eff_seed)
        info["goal_reached"] = False
        info["terminated"] = False
        info["truncated"] = False
        return obs, info

    def step(self, action):
        obs, reward, term, trunc, info = self.env.step(action)
        info["grid_hash"] = self._grid_hash()
        info["goal_reached"] = bool(term and float(reward) > 0.0)
        info["last_step_reward"] = float(reward)
        info["terminated"] = bool(term)
        info["truncated"] = bool(trunc)
        return obs, reward, term, trunc, info


def make_env(config: dict | None = None):
    import minigrid  # noqa: F401  (registers MiniGrid envs)

    config = config or {}
    maze_id = config.get("maze_id", "MiniGrid-FourRooms-v0")
    base = gym.make(maze_id, render_mode="rgb_array")
    try:
        actions_obj = base.unwrapped.actions
        action_names = ["left", "right", "forward"]
        full_indices = []
        for name in action_names:
            val = actions_obj[name]
            full_indices.append(int(getattr(val, "value", val)))
        assert full_indices == sorted(full_indices) and len(set(full_indices)) == 3
    except Exception:
        base.close()
        raise

    frame_skip = int(config.get("frame_skip", 1))
    layout_mode = config.get("maze_layout_mode", "fixed")
    fixed_layout_seed = int(config.get("fixed_layout_seed", 12345))
    base_seed = int(config.get("seed", 0))

    red = ReducedActionWrapper(base, full_indices)
    perm = ActionPermutationWrapper(red, action_dim=len(full_indices))
    fs = FrameSkipWrapper(perm, frame_skip=frame_skip, rgb_source="render")
    env = _MazeScorerWrapper(fs, layout_mode, fixed_layout_seed, base_seed)

    metadata = {
        "game": "maze",
        "maze_id": maze_id,
        "action_dim": len(full_indices),
        "action_names": action_names,
        "full_action_indices": full_indices,
        "frame_skip": frame_skip,
        "rgb_source": "render",
        "maze_layout_mode": layout_mode,
        "fixed_layout_seed": fixed_layout_seed if layout_mode == "fixed" else None,
        "base_seed": base_seed,
        "layout_seed_rule": (
            "every reset uses fixed_layout_seed"
            if layout_mode == "fixed"
            else "PCG64(seed+200000) draw on every episode reset; base seed from reset(seed) or config seed"
        ),
        "reward_note": "MiniGrid native goal reward is positive (typically 1 - 0.9*steps/max_steps)",
    }
    return env, metadata


if __name__ == "__main__":
    env, meta = make_env({})
    obs, info = env.reset(seed=12345)
    print(meta)
    print(obs.shape, obs.dtype, info["grid_hash"])
    env.close()
