"""Integration tests for subprocess environment workers (run with .venv python)."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from environments.worker_client import WorkerClient

REPO_ROOT = Path(__file__).resolve().parent.parent
ENV_PATHS_FILE = REPO_ROOT / "env_paths.json"

try:
    import psutil
except Exception:  # pragma: no cover
    psutil = None


def _load_env_paths() -> dict:
    if ENV_PATHS_FILE.is_file():
        try:
            return json.loads(ENV_PATHS_FILE.read_text())
        except Exception:
            return {}
    return {}


def _interpreter_for(game: str) -> str | None:
    data = _load_env_paths()
    key = "mario_python" if game == "mario" else "gym_python"
    venv_name = ".venv-mario" if game == "mario" else ".venv-gym"
    cand = data.get(key)
    if cand and os.path.exists(str(cand)):
        return str(cand)
    fallback = REPO_ROOT / venv_name / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if fallback.exists():
        return str(fallback)
    return None


GYM_AVAILABLE = _interpreter_for("pong") is not None and _interpreter_for("maze") is not None
MARIO_AVAILABLE = _interpreter_for("mario") is not None
GYM_REASON = "gym worker venv/interpreter (.venv-gym or env_paths.json gym_python) not available"
MARIO_REASON = "mario worker venv/interpreter (.venv-mario or env_paths.json mario_python) not available"


def _pid_exists(pid: int) -> bool:
    if psutil is not None:
        return bool(psutil.pid_exists(pid))
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _assert_dead(pid: int, timeout_s: float = 5.0) -> None:
    import time

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if not _pid_exists(pid):
            return
        time.sleep(0.05)
    raise AssertionError(f"child PID {pid} still alive after {timeout_s}s")


def _check_payload(reply: dict, raw_advanced_expected_zero: bool = False) -> None:
    assert "agent" in reply and "scorer" in reply
    agent = reply["agent"]
    scorer = reply["scorer"]
    assert set(agent.keys()) == {"rgb", "reward", "terminated", "truncated"}
    rgb = agent["rgb"]
    assert isinstance(rgb, np.ndarray)
    assert rgb.dtype == np.uint8
    assert rgb.shape == (64, 64, 3)
    assert type(agent["reward"]) is float
    assert type(agent["terminated"]) is bool
    assert type(agent["truncated"]) is bool
    assert "perm" not in agent and "info" not in agent

    for key in (
        "raw_frames_advanced",
        "raw_frames_total",
        "episode_raw_frames",
        "episode_return_raw",
        "episode_decision_steps",
        "perm_id",
    ):
        assert key in scorer, f"missing scorer field {key}"
    assert type(scorer["perm_id"]) is int
    if raw_advanced_expected_zero:
        assert scorer["raw_frames_advanced"] == 0
    else:
        assert scorer["raw_frames_advanced"] >= 1


def _run_trace(game: str, seed: int, config: dict | None = None) -> tuple[list[str], list[float]]:
    actions = None
    client = WorkerClient(game, python_exe=_interpreter_for(game), config=config or {}, timeout=60.0)
    try:
        dim = int(client.metadata["action_dim"])
        actions = [i % dim for i in range(40)]
        hashes: list[str] = []
        rewards: list[float] = []
        reply = client.reset(seed=seed)
        _check_payload(reply, raw_advanced_expected_zero=True)
        ep_idx = 0
        for a in actions:
            step_out = client.step(a)
            agent = step_out["agent"]
            hashes.append(hashlib.sha256(agent["rgb"].tobytes()).hexdigest())
            rewards.append(float(agent["reward"]))
            if agent["terminated"] or agent["truncated"]:
                ep_idx += 1
                client.reset(seed=seed + ep_idx)
        return hashes, rewards
    finally:
        client.close()


def _determinism_case(game: str, seed: int, config: dict | None = None) -> None:
    h1, r1 = _run_trace(game, seed, config)
    h2, r2 = _run_trace(game, seed, config)
    frame_matches = sum(a == b for a, b in zip(h1, h2))
    reward_matches = sum(a == b for a, b in zip(r1, r2))
    frame_rate = frame_matches / len(h1)
    reward_rate = reward_matches / len(r1)
    assert h1 == h2 and r1 == r2, (
        f"{game} determinism mismatch: frame SHA-256 match rate={frame_rate:.4f} "
        f"({frame_matches}/{len(h1)}), reward match rate={reward_rate:.4f} "
        f"({reward_matches}/{len(r1)})"
    )


@pytest.mark.skipif(not GYM_AVAILABLE, reason=GYM_REASON)
def test_pong_determinism():
    _determinism_case("pong", 123)


@pytest.mark.skipif(not GYM_AVAILABLE, reason=GYM_REASON)
def test_maze_determinism():
    _determinism_case("maze", 12345, {"maze_layout_mode": "fixed", "fixed_layout_seed": 12345})


@pytest.mark.mario
@pytest.mark.skipif(not MARIO_AVAILABLE, reason=MARIO_REASON)
def test_mario_determinism():
    _determinism_case("mario", 123)


@pytest.mark.skipif(not GYM_AVAILABLE, reason=GYM_REASON)
@pytest.mark.parametrize("game", ["pong", "maze"])
def test_agent_payload_contract(game):
    with WorkerClient(game, python_exe=_interpreter_for(game), timeout=60.0) as client:
        reset_out = client.reset(seed=0)
        _check_payload(reset_out, raw_advanced_expected_zero=True)
        for a in (0, 1):
            out = client.step(a)
            _check_payload(out, raw_advanced_expected_zero=False)
            assert out["scorer"]["perm_id"] == 0
        dim = int(client.metadata["action_dim"])
        swap = [1, 0] + list(range(2, dim))
        pid_swap = client.set_perm(swap)
        assert type(pid_swap) is int and pid_swap != 0
        assert client.step(0)["scorer"]["perm_id"] == pid_swap
        assert client.set_perm(list(range(dim))) == 0
        assert client.step(0)["scorer"]["perm_id"] == 0
        meta = client.metadata
        assert meta["action_dim"] >= 3
        assert "frame_skip" in meta


@pytest.mark.mario
@pytest.mark.skipif(not MARIO_AVAILABLE, reason=MARIO_REASON)
def test_mario_payload_and_metadata():
    with WorkerClient("mario", python_exe=_interpreter_for("mario"), timeout=60.0) as client:
        meta = client.metadata
        assert meta["action_dim"] == 6
        assert meta["action0_bitmask"] == 0
        assert meta["button_bitmasks"][0] == 0
        _check_payload(client.reset(seed=123), raw_advanced_expected_zero=True)
        out = client.step(1)
        _check_payload(out, raw_advanced_expected_zero=False)
        for field in ("score", "x_pos", "progress_max", "flag_get", "death"):
            assert field in out["scorer"]


@pytest.mark.skipif(not GYM_AVAILABLE, reason=GYM_REASON)
def test_maze_fixed_and_random_layouts():
    fixed_hashes = []
    with WorkerClient(
        "maze",
        python_exe=_interpreter_for("maze"),
        config={"maze_layout_mode": "fixed", "fixed_layout_seed": 12345},
        timeout=60.0,
    ) as client:
        for ep in range(3):
            out = client.reset(seed=12345 + ep)
            fixed_hashes.append(out["scorer"]["grid_hash"])
        client.step(2)
        fixed_hashes.append(client.reset(seed=999)["scorer"]["grid_hash"])
    assert len(set(fixed_hashes)) == 1, f"fixed layout hash changed: {fixed_hashes}"

    random_hashes = []
    with WorkerClient(
        "maze",
        python_exe=_interpreter_for("maze"),
        config={"maze_layout_mode": "random_per_episode", "seed": 0},
        timeout=60.0,
    ) as client:
        random_hashes.append(client.reset(seed=7)["scorer"]["grid_hash"])
        for ep in range(3):
            random_hashes.append(client.reset(seed=None)["scorer"]["grid_hash"])
    # Compare initial -> reset1 -> reset2 -> reset3 (the 3 reset transitions).
    transitions_changed = sum(
        random_hashes[i] != random_hashes[i + 1] for i in range(len(random_hashes) - 1)
    )
    print(
        f"random_per_episode hashes={random_hashes} changed_transitions={transitions_changed}/3",
        flush=True,
    )
    assert transitions_changed >= 2, f"random layouts barely changed: {random_hashes}"


@pytest.mark.skipif(not GYM_AVAILABLE, reason=GYM_REASON)
def test_clean_close_and_idempotence():
    clients = []
    pids = []
    try:
        for game in ("maze", "pong"):
            c = WorkerClient(game, python_exe=_interpreter_for(game), timeout=60.0)
            clients.append(c)
            c.reset(seed=0)
            pids.append(c.pid)
            assert not c.closed
            c.close()
            assert c.closed
            c.close()  # idempotent second call
            assert c.closed
        for pid in pids:
            _assert_dead(pid, timeout_s=5.0)
    finally:
        for c in clients:
            c.close()
        for pid in pids:
            if _pid_exists(pid):
                try:
                    os.kill(pid, 9)
                except Exception:
                    pass


@pytest.mark.mario
@pytest.mark.skipif(not MARIO_AVAILABLE, reason=MARIO_REASON)
def test_mario_clean_close():
    c = WorkerClient("mario", python_exe=_interpreter_for("mario"), timeout=60.0)
    try:
        c.reset(seed=0)
        pid = c.pid
    finally:
        c.close()
    c.close()
    assert c.closed
    _assert_dead(pid, timeout_s=5.0)
