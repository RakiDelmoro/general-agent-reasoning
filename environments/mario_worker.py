"""Mario worker environment factory (runs inside .venv-mario Python 3.13 child)."""

from __future__ import annotations

import gymnasium as gym
from gymnasium import spaces

from environments.common_wrappers import ActionPermutationWrapper, FrameSkipWrapper

MARIO_6 = [
    [],
    ["right"],
    ["right", "A"],
    ["A"],
    ["right", "B"],
    ["right", "A", "B"],
]

# Verified against nes_py/wrappers/joypad_space.py (_button_map).
_BUTTON_MAP_FALLBACK = {
    "right": 0b10000000,
    "left": 0b01000000,
    "down": 0b00100000,
    "up": 0b00010000,
    "start": 0b00001000,
    "select": 0b00000100,
    "B": 0b00000010,
    "A": 0b00000001,
    "NOOP": 0,
}


def _bitmask(buttons, button_map) -> int:
    mask = 0
    for b in buttons:
        mask |= int(button_map[b])
    return int(mask)


class DiscreteButtonSetWrapper(gym.ActionWrapper):
    """Explicit discrete action index -> NES controller button bitmask wrapper."""

    def __init__(self, env, combos, button_map):
        super().__init__(env)
        self.bitmasks = [_bitmask(c, button_map) for c in combos]
        self.action_space = spaces.Discrete(len(self.bitmasks))

    def action(self, action):
        return int(self.bitmasks[int(action)])


class _MarioScorerWrapper(gym.Wrapper):
    def __init__(self, env, reward_mode: str, score_scale: float):
        super().__init__(env)
        if reward_mode not in ("env", "score_delta"):
            raise ValueError(f"mario_reward must be 'env' or 'score_delta', got {reward_mode!r}")
        self.reward_mode = reward_mode
        self.score_scale = float(score_scale)
        self.progress_max = 0.0
        self.score_prev = 0.0

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        self.progress_max = float(info.get("x_pos", 0.0))
        self.score_prev = float(info.get("score", 0.0))
        info["progress_max"] = self.progress_max
        info["flag_get"] = bool(info.get("flag_get", False))
        info["death"] = False
        return obs, info

    def step(self, action):
        obs, native_reward, term, trunc, info = self.env.step(action)
        score_now = float(info.get("score", self.score_prev))
        if self.reward_mode == "score_delta":
            agent_reward = (score_now - self.score_prev) * self.score_scale
        else:
            agent_reward = float(native_reward)
        self.score_prev = score_now

        x_pos = float(info.get("x_pos", 0.0))
        self.progress_max = max(self.progress_max, x_pos)
        flag_get = bool(info.get("flag_get", False))
        info["x_pos"] = x_pos
        info["score"] = info.get("score", 0)
        info["progress_max"] = self.progress_max
        info["flag_get"] = flag_get
        info["death"] = bool(term and not flag_get)
        info["native_reward_sum"] = float(info.get("native_reward_sum", native_reward))
        return obs, float(agent_reward), bool(term), bool(trunc), info


def make_env(config: dict | None = None):
    import gym_super_mario_bros  # noqa: F401  (registers SuperMarioBros-* envs)

    config = config or {}
    env_id = config.get("mario_env_id", "SuperMarioBros-1-1-v0")
    base = gym.make(env_id, max_episode_steps=4500, render_mode="rgb_array")

    button_map = dict(_BUTTON_MAP_FALLBACK)
    encoder = None
    try:
        from nes_py.wrappers.joypad_space import JoypadSpace

        button_map.update({k: int(v) for k, v in JoypadSpace._button_map.items()})
        candidate = JoypadSpace(base, MARIO_6)
        if int(candidate._action_map[0]) != 0 or int(candidate.action_space.n) != len(MARIO_6):
            raise RuntimeError("JoypadSpace verification failed (action 0 must press zero buttons)")
        encoder = candidate
        encoder_name = "JoypadSpace"
    except Exception:
        encoder = None

    if encoder is None:
        encoder = DiscreteButtonSetWrapper(base, MARIO_6, button_map)
        encoder_name = "DiscreteButtonSetWrapper"

    bitmasks = [_bitmask(c, button_map) for c in MARIO_6]
    if bitmasks[0] != 0:
        base.close()
        raise RuntimeError(f"action 0 must have zero button bitmask, got {bitmasks[0]}")
    print(f"[mario_worker] encoder={encoder_name} MARIO_6={MARIO_6} bitmasks={bitmasks}", flush=True)

    frame_skip = int(config.get("frame_skip", 4))
    reward_mode = config.get("mario_reward", "env")
    score_scale = float(config.get("mario_score_reward_scale", 0.01))

    perm = ActionPermutationWrapper(encoder, action_dim=len(MARIO_6))
    fs = FrameSkipWrapper(perm, frame_skip=frame_skip, rgb_source="obs")
    env = _MarioScorerWrapper(fs, reward_mode, score_scale)

    metadata = {
        "game": "mario",
        "mario_env_id": env_id,
        "action_dim": len(MARIO_6),
        "action_names": [list(c) for c in MARIO_6],
        "button_combos": [list(c) for c in MARIO_6],
        "button_bitmasks": bitmasks,
        "action_encoder": encoder_name,
        "action0_bitmask": bitmasks[0],
        "frame_skip": frame_skip,
        "rgb_source": "obs",
        "mario_reward": reward_mode,
        "mario_score_reward_scale": score_scale,
        "reward_note": (
            "native dense-shaped reward (clipped to (-15, 15) per raw step by env), summed over raw window"
            if reward_mode == "env"
            else "score_delta: (score_after - score_before) * mario_score_reward_scale; scorer-only reward shaping"
        ),
    }
    return env, metadata


if __name__ == "__main__":
    env, meta = make_env({})
    obs, info = env.reset(seed=0)
    print(meta)
    print(obs.shape, obs.dtype)
    env.close()
