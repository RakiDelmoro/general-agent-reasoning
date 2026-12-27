"""Simple prior/random policies with deterministic per-episode eval seeds."""
from __future__ import annotations

import copy

import torch


class _BaseSimple:
    def __init__(self, cfg: dict, action_dim: int, device: str = "cuda", seed: int = 0):
        self.cfg = copy.deepcopy(cfg)
        self.action_dim = int(action_dim)
        self.device = device
        self.seed = int(seed)
        self.rng = torch.Generator(device="cpu").manual_seed(self.seed)
        self.eval_rng = torch.Generator(device="cpu").manual_seed(12345)
        self._eval = False
        self.eval_ep_idx = 0
        self._first_act_of_ep = True
        self._ep_boundary_counted = False

    def eval_mode(self, flag: bool = True):
        if bool(flag) and not self._eval:
            self.eval_ep_idx = 0
            self._first_act_of_ep = True
            self._ep_boundary_counted = False
        self._eval = bool(flag)
        return self

    def run_shared_warmup(self, records) -> None:
        return None

    def observe(self, reward, next_obs_rgb_uint8, terminated, truncated) -> None:
        if terminated or truncated:
            self._mark_boundary()

    def end_episode(self) -> None:
        self._mark_boundary()
        self._first_act_of_ep = True
        self._ep_boundary_counted = False

    def _mark_boundary(self) -> None:
        if self._eval and not self._ep_boundary_counted:
            self.eval_ep_idx += 1
            self._ep_boundary_counted = True
        self._first_act_of_ep = True

    def _draw_gen(self) -> torch.Generator:
        if self._eval:
            if self._first_act_of_ep:
                self.eval_rng.manual_seed(12345 + self.eval_ep_idx * 1000003)
            return self.eval_rng
        return self.rng

    def state_dict(self) -> dict:
        return {
            "rng": self.rng.get_state(),
            "eval_rng": self.eval_rng.get_state(),
            "eval": bool(self._eval),
            "eval_ep_idx": int(self.eval_ep_idx),
            "first_act": bool(self._first_act_of_ep),
            "boundary_counted": bool(self._ep_boundary_counted),
            "cfg": copy.deepcopy(self.cfg),
            "action_dim": self.action_dim,
            "seed": self.seed,
        }

    def load_state_dict(self, sd: dict):
        self.rng.set_state(sd["rng"])
        self.eval_rng.set_state(sd["eval_rng"])
        self._eval = bool(sd["eval"])
        self.eval_ep_idx = int(sd["eval_ep_idx"])
        self._first_act_of_ep = bool(sd["first_act"])
        self._ep_boundary_counted = bool(sd["boundary_counted"])
        return self

    def snapshot_for_eval(self):
        snap = copy.deepcopy(self)
        snap._eval = True
        snap.eval_ep_idx = 0
        snap._first_act_of_ep = True
        snap._ep_boundary_counted = False
        snap.rng.manual_seed(12345)
        snap.eval_rng.manual_seed(12345)
        return snap


class Random(_BaseSimple):
    def act(self, obs_rgb_uint8) -> int:
        gen = self._draw_gen()
        a = int(torch.randint(self.action_dim, (1,), generator=gen).item())
        self._first_act_of_ep = False
        return a


class RunRightPriorSample(_BaseSimple):
    def __init__(self, cfg: dict, action_dim: int, device: str = "cuda", seed: int = 0):
        super().__init__(cfg, action_dim, device, seed)
        base = torch.tensor([0.0, 0.3, 0.25, 0.1, 0.35, 0.3], dtype=torch.float32)[: self.action_dim]
        if base.numel() < self.action_dim:
            base = torch.cat([base, torch.zeros(self.action_dim - base.numel())])
        s = base.sum()
        self.priors = base / s if float(s) > 0 else torch.full((self.action_dim,), 1.0 / self.action_dim)

    def state_dict(self) -> dict:
        sd = super().state_dict()
        sd["priors"] = self.priors.clone()
        return sd

    def load_state_dict(self, sd: dict):
        super().load_state_dict(sd)
        if "priors" in sd:
            self.priors = sd["priors"].clone()
        return self

    def act(self, obs_rgb_uint8) -> int:
        gen = self._draw_gen()
        a = int(torch.multinomial(self.priors, 1, generator=gen).item())
        self._first_act_of_ep = False
        return a


class RunRightPriorArgmax(_BaseSimple):
    def __init__(self, cfg: dict, action_dim: int, device: str = "cuda", seed: int = 0):
        super().__init__(cfg, action_dim, device, seed)
        base = torch.tensor([0.0, 0.3, 0.25, 0.1, 0.35, 0.3], dtype=torch.float32)[: self.action_dim]
        if base.numel() < self.action_dim:
            base = torch.cat([base, torch.zeros(self.action_dim - base.numel())])
        self.action = int(torch.argmax(base).item())

    def act(self, obs_rgb_uint8) -> int:
        self._first_act_of_ep = False
        return self.action
