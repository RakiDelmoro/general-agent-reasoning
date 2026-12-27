"""Pong ALE worker environment factory (runs inside the game worker subprocess)."""

from __future__ import annotations

from environments.common_wrappers import (
    ActionPermutationWrapper,
    FrameSkipWrapper,
    ReducedActionWrapper,
)

PONG_ACTION_NAMES = ["NOOP", "FIRE", "UP", "DOWN"]


def _meaning_name(m) -> str:
    if isinstance(m, str):
        return m
    return str(getattr(m, "name", m))


def make_env(config: dict | None = None):
    import gymnasium as gym
    import ale_py

    gym.register_envs(ale_py)
    config = config or {}
    base = gym.make(
        "ALE/Pong-v5",
        frameskip=1,
        repeat_action_probability=0.0,
        render_mode="rgb_array",
    )
    meanings = [_meaning_name(m) for m in base.unwrapped.get_action_meanings()]
    # ALE/Pong-v5 minimal meanings are ['NOOP', 'FIRE', 'RIGHT', 'LEFT', ...]: ALE labels
    # vertical paddle movement RIGHT (paddle up, full index 2) and LEFT (paddle down, full index 3).
    # Verified empirically by pixel diff of paddle columns (action 2 -> y 34..111 up; action 3 -> y 96..193 down).
    resolved_names = []
    full_indices = []
    fallback = {"UP": "RIGHT", "DOWN": "LEFT"}
    for target in PONG_ACTION_NAMES:
        matches = [i for i, name in enumerate(meanings) if name.upper() == target]
        used_name = target
        if not matches and target in fallback:
            used_name = fallback[target]
            matches = [i for i, name in enumerate(meanings) if name.upper() == used_name]
        if not matches:
            base.close()
            raise RuntimeError(f"action {target!r} (fallback {used_name!r}) not in ALE meanings {meanings}")
        resolved_names.append(used_name)
        full_indices.append(int(matches[0]))

    frame_skip = int(config.get("frame_skip", 4))
    red = ReducedActionWrapper(base, full_indices)
    perm = ActionPermutationWrapper(red, action_dim=len(full_indices))
    env = FrameSkipWrapper(perm, frame_skip=frame_skip, rgb_source="obs")
    metadata = {
        "game": "pong",
        "env_id": "ALE/Pong-v5",
        "action_dim": len(full_indices),
        "action_names": list(PONG_ACTION_NAMES),
        "full_action_indices": full_indices,
        "action_meanings": meanings,
        "resolved_ale_action_names": resolved_names,
        "action_mapping_note": (
            "UP/DOWN resolved via RIGHT/LEFT fallback in ALE Pong minimal set"
            if resolved_names != PONG_ACTION_NAMES else "direct name lookup"
        ),
        "frame_skip": frame_skip,
        "rgb_source": "obs",
        "reward_note": "native ALE points summed over executed raw frames",
    }
    return env, metadata


if __name__ == "__main__":
    env, meta = make_env({})
    obs, info = env.reset(seed=0)
    print(meta)
    print(obs.shape, obs.dtype)
    env.close()
