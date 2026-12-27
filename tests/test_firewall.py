from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np

from gar.core.agent import GAR1
from gar.core.config import load_config

BANNED = [
    "pong", "mario", "maze", "paddle", "goomba", "x_pos", "y_pos",
    "ale_py", "gymnasium", "import gym",
]


def test_core_source_token_firewall():
    core_dir = Path(__file__).resolve().parents[1] / "gar" / "core"
    files = sorted(core_dir.glob("*.py"))
    assert len(files) >= 8
    for path in files:
        text = path.read_text(encoding="utf-8").lower()
        for token in BANNED:
            assert token not in text, f"Banned token {token!r} found in {path.name}"


def test_canonical_agent_signatures():
    act_params = list(inspect.signature(GAR1.act).parameters)
    obs_params = list(inspect.signature(GAR1.observe).parameters)
    assert act_params == ["self", "obs_rgb_uint8"]
    assert obs_params == ["self", "reward", "next_obs_rgb_uint8", "terminated", "truncated"]


class _SpyClient:
    """Firewall spy ensuring only the 4-key sensory payload reaches an agent."""

    def __init__(self, client):
        self.client = client
        self.agent_payloads_seen = []

    @staticmethod
    def _check(agent_payload):
        assert set(agent_payload.keys()) == {"rgb", "reward", "terminated", "truncated"}
        assert isinstance(agent_payload["rgb"], np.ndarray)
        assert agent_payload["rgb"].dtype == np.uint8
        assert agent_payload["rgb"].shape == (64, 64, 3)
        assert isinstance(agent_payload["reward"], float)
        assert isinstance(agent_payload["terminated"], bool)
        assert isinstance(agent_payload["truncated"], bool)
        return agent_payload

    def reset(self, **kwargs):
        r = self.client.reset(**kwargs)
        p = dict(self._check(r["agent"]))
        self.agent_payloads_seen.append(p)
        return p

    def step(self, action):
        r = self.client.step(action)
        p = dict(self._check(r["agent"]))
        self.agent_payloads_seen.append(p)
        return p


def test_spy_payload_has_exact_four_keys(device_name):
    class FakeBackend:
        def reset(self, **kwargs):
            return {
                "agent": {"rgb": np.zeros((64, 64, 3), dtype=np.uint8), "reward": 0.0,
                          "terminated": False, "truncated": False},
                "scorer": {"score": 999, "x_pos": 1234, "raw_frames_advanced": 0},
            }

        def step(self, action):
            return {
                "agent": {"rgb": np.ones((64, 64, 3), dtype=np.uint8), "reward": -1.0,
                          "terminated": False, "truncated": False},
                "scorer": {"score": 1000, "x_pos": 1238, "raw_frames_advanced": 4},
            }

    spy = _SpyClient(FakeBackend())
    agent = GAR1(load_config(), action_dim=4, device=device_name, seed=0)
    obs = spy.reset(seed=1)
    a = agent.act(obs["rgb"])
    nxt = spy.step(a)
    agent.observe(nxt["reward"], nxt["rgb"], nxt["terminated"], nxt["truncated"])
    assert len(spy.agent_payloads_seen) == 2
