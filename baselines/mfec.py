"""Model-Free Episodic Control (MFEC) baseline on frozen sensory-lens keys.

Pure classic episodic Monte Carlo rule: each episode's undiscounted trajectory is
converted to discounted Monte Carlo returns R_t with discount ``memory.gamma``
and folded into a key-value episodic store. A transition updates an existing
note for the same action when its nearest cosine distance is below
``memory.merge_dist`` (running average of returns, visit count +1, LRU stamp),
otherwise a new note is inserted (or the least-recently-used note is evicted).
Action values are Gaussian-kernel weighted means of the K nearest stored
returns for each action; actions with no stored notes receive the neutral prior
0.0. No gradients, bootstrapping, or learned weights are used.
"""
from __future__ import annotations

import numpy as np
import torch

from gar.core.adapters import gray_to_uint8, rgb_to_gray
from gar.core.lens import FeatureTracker, SensoryLens


def _section(cfg: dict, name: str, hint_keys: tuple[str, ...] = ()) -> dict:
    if isinstance(cfg.get(name), dict):
        return cfg[name]
    if any(k in cfg for k in hint_keys):
        return cfg
    return {}


@torch.no_grad()
def _gray_u8(obs) -> np.ndarray:
    if isinstance(obs, np.ndarray) and obs.ndim == 2 and obs.dtype == np.uint8:
        return obs.copy()
    return gray_to_uint8(rgb_to_gray(obs, device="cpu")).cpu().numpy()


@torch.no_grad()
def _gray_float(gray_u8: np.ndarray, device: str | torch.device) -> torch.Tensor:
    return torch.as_tensor(gray_u8, device=device, dtype=torch.float32) / 255.0


class MFEC:
    def __init__(self, cfg: dict, action_dim: int, device: str = "cuda", seed: int = 0):
        self.cfg = cfg
        self.action_dim = int(action_dim)
        self.device = device
        self.seed = int(seed)
        lcfg = _section(cfg, "lens", ("warmup_steps",))
        mcfg = _section(cfg, "memory", ("max_notes", "merge_dist"))
        pcfg = _section(cfg, "policy", ("eps_random",))

        self.max_notes = int(mcfg.get("max_notes", 20000))
        self.merge_dist = float(mcfg.get("merge_dist", 0.002))
        self.k_neighbors = int(mcfg.get("k_neighbors", 10))
        self.sigma_k = float(mcfg.get("sigma_k", 0.15))
        self.gamma = float(mcfg.get("gamma", 0.95))
        self.eps_random = float(pcfg.get("eps_random", 0.05))
        self.warmup_steps = int(lcfg.get("warmup_steps", 2000))

        self.lens = SensoryLens(lcfg if lcfg else cfg.get("lens", {}), self.action_dim, device)
        self.tracker = FeatureTracker(self.lens)
        d_k = int(self.lens.d_k)

        self.keys = torch.zeros(self.max_notes, d_k, dtype=torch.float32, device=device)
        self.actions = torch.zeros(self.max_notes, dtype=torch.int64, device=device)
        self.Q = torch.zeros(self.max_notes, dtype=torch.float32, device=device)
        self.n = torch.zeros(self.max_notes, dtype=torch.int64, device=device)
        self.last_t = torch.zeros(self.max_notes, dtype=torch.int64, device=device)
        self.size = 0
        self.evicted_visits = 0
        self.total_updates = 0
        self.step_counter = 0

        self._eval = False
        self.tie_rng = torch.Generator(device="cpu").manual_seed(self.seed + 101)
        self.eps_rng = torch.Generator(device="cpu").manual_seed(self.seed + 202)
        self.warm_rng = torch.Generator(device="cpu").manual_seed(self.seed + 303)

        self._ep_keys: list[torch.Tensor] = []
        self._ep_actions: list[int] = []
        self._ep_rewards: list[float] = []
        self._pending: tuple[torch.Tensor, int] | None = None
        self._warm_records: list[tuple] = []

    def lens_sha256(self) -> str:
        return self.lens.lens_sha256()

    def eval_mode(self, flag: bool = True):
        self._eval = bool(flag)
        return self

    def _random_action(self, rng: torch.Generator) -> int:
        return int(torch.randint(self.action_dim, (1,), generator=rng).item())

    def _select_action(self, k: torch.Tensor) -> int:
        q = self._q_values(k)
        if not self._eval and float(torch.rand(1, generator=self.eps_rng).item()) < self.eps_random:
            return self._random_action(self.eps_rng)
        mx = q.max()
        candidates = torch.nonzero(q == mx, as_tuple=False).squeeze(1)
        pick = int(torch.randint(candidates.numel(), (1,), generator=self.tie_rng).item())
        return int(candidates[pick].item())

    def act(self, obs_rgb_uint8) -> int:
        if not bool(self.lens.lens_frozen):
            a = self._random_action(self.warm_rng)
            self._pending = (obs_rgb_uint8, a)
            return a
        enc = self.tracker.encode(_gray_u8(obs_rgb_uint8))
        k = enc["k"].float().flatten().clone()
        a = self._select_action(k)
        self._last_enc = enc
        self._pending = (k, a)
        return a

    @torch.no_grad()
    def observe(self, reward, next_obs_rgb_uint8, terminated, truncated) -> None:
        term, trunc = bool(terminated), bool(truncated)
        if not bool(self.lens.lens_frozen):
            if self._pending is not None:
                obs, a = self._pending
                self._warm_records.append((_gray_u8(obs), int(a), float(reward), _gray_u8(next_obs_rgb_uint8), term, trunc))
                self._pending = None
            if len(self._warm_records) >= self.warmup_steps:
                records = self._warm_records
                self._warm_records = []
                self.run_shared_warmup(records)
            return

        if self._pending is not None:
            k, a = self._pending
            self._ep_keys.append(k)
            self._ep_actions.append(int(a))
            self._ep_rewards.append(float(reward))
            self._pending = None
        f_next = self.lens.f_tilde(_gray_u8(next_obs_rgb_uint8))
        last_enc = getattr(self, "_last_enc", None)
        if last_enc is not None:
            self.tracker.advance(f_next, last_enc["hf_t"], last_enc["hs_t"], term, trunc)
        else:
            self.tracker.reset_traces()

    def run_shared_warmup(self, records) -> None:
        if bool(self.lens.lens_frozen):
            return
        gray_records = []
        for rgb_t, a, r, next_rgb, term, trunc in records:
            gray_records.append((_gray_u8(rgb_t), int(a), float(r), _gray_u8(next_rgb), bool(term), bool(trunc)))
        self.lens.freeze_from_grays(gray_records)

        seg_keys: list[torch.Tensor] = []
        seg_actions: list[int] = []
        seg_rewards: list[float] = []
        for gray_t, a, r, next_gray, term, trunc in gray_records:
            enc = self.tracker.encode(gray_t)
            k = enc["k"].float().flatten().clone()
            seg_keys.append(k)
            seg_actions.append(int(a))
            seg_rewards.append(float(r))
            f_next = self.lens.f_tilde(next_gray)
            self.tracker.advance(f_next, enc["hf_t"], enc["hs_t"], term, trunc)
            if term or trunc:
                self._flush_mc_segment(seg_keys, seg_actions, seg_rewards)
                seg_keys, seg_actions, seg_rewards = [], [], []
        if seg_keys:
            self._flush_mc_segment(seg_keys, seg_actions, seg_rewards)
        self.tracker.reset_traces()
        self._last_enc = None
        self._ep_keys, self._ep_actions, self._ep_rewards = [], [], []

    def _nearest_for_action(self, k: torch.Tensor, a: int) -> tuple[int, float]:
        idx = torch.nonzero(self.actions[: self.size] == int(a), as_tuple=False).squeeze(1)
        if idx.numel() == 0:
            return -1, float("inf")
        d = 1.0 - self.keys[idx] @ k
        pos = int(torch.argmin(d).item())
        return int(idx[pos].item()), float(d[pos].item())

    def _flush_mc_segment(self, keys: list[torch.Tensor], actions: list[int], rewards: list[float]) -> None:
        if not keys:
            return
        returns = [0.0] * len(rewards)
        running = 0.0
        for t in range(len(rewards) - 1, -1, -1):
            running = rewards[t] + self.gamma * running
            returns[t] = running
        for k, a, ret in zip(keys, actions, returns):
            self._write_mc(k, a, ret)

    def _write_mc(self, k: torch.Tensor, a: int, ret: float) -> None:
        self.step_counter += 1
        j_star, d_star = self._nearest_for_action(k, a)
        if j_star >= 0 and d_star < self.merge_dist:
            n_old = float(self.n[j_star].item())
            self.Q[j_star] = (n_old * self.Q[j_star] + float(ret)) / (n_old + 1.0)
            self.n[j_star] += 1
            self.last_t[j_star] = self.step_counter
        else:
            if self.size < self.max_notes:
                slot = self.size
                self.size += 1
            else:
                slot = int(torch.argmin(self.last_t[: self.size]).item())
                self.evicted_visits += int(self.n[slot].item())
            self.keys[slot].copy_(k)
            self.actions[slot] = int(a)
            self.Q[slot] = float(ret)
            self.n[slot] = 1
            self.last_t[slot] = self.step_counter
        self.total_updates += 1

    def _q_values(self, k: torch.Tensor) -> torch.Tensor:
        q = torch.zeros(self.action_dim, dtype=torch.float32, device=self.device)
        if self.size == 0:
            return q
        for a in range(self.action_dim):
            idx = torch.nonzero(self.actions[: self.size] == a, as_tuple=False).squeeze(1)
            if idx.numel() == 0:
                continue
            d = 1.0 - self.keys[idx] @ k
            kk = min(self.k_neighbors, int(idx.numel()))
            vals, pos = torch.topk(d, k=kk, largest=False)
            nn_idx = idx[pos]
            w = torch.exp(-(vals * vals) / (2.0 * self.sigma_k * self.sigma_k))
            denom = w.sum()
            if float(denom.item()) > 0.0:
                q[a] = (w * self.Q[nn_idx]).sum() / denom
        return q

    def end_episode(self) -> None:
        if self._ep_keys:
            keys, actions, rewards = self._ep_keys, self._ep_actions, self._ep_rewards
            self._ep_keys, self._ep_actions, self._ep_rewards = [], [], []
            self._flush_mc_segment(keys, actions, rewards)
        self._pending = None
        self.tracker.reset_traces()

    @torch.no_grad()
    def state_dict(self) -> dict:
        ep_keys = torch.stack(self._ep_keys).cpu() if self._ep_keys else torch.zeros(0, self.keys.shape[1])
        return {
            "lens": self.lens.state_dict(),
            "keys": self.keys.detach().clone(),
            "actions": self.actions.detach().clone(),
            "Q": self.Q.detach().clone(),
            "n": self.n.detach().clone(),
            "last_t": self.last_t.detach().clone(),
            "size": int(self.size),
            "evicted_visits": int(self.evicted_visits),
            "total_updates": int(self.total_updates),
            "step_counter": int(self.step_counter),
            "ep_keys": ep_keys,
            "ep_actions": [int(a) for a in self._ep_actions],
            "ep_rewards": [float(r) for r in self._ep_rewards],
            "tie_rng": self.tie_rng.get_state(),
            "eps_rng": self.eps_rng.get_state(),
            "warm_rng": self.warm_rng.get_state(),
            "eval": bool(self._eval),
        }

    @torch.no_grad()
    def load_state_dict(self, sd: dict):
        if "lens" in sd:
            self.lens.load_state_dict(sd["lens"])
        for name in ("keys", "actions", "Q", "n", "last_t"):
            dst = getattr(self, name)
            src = sd[name].to(device=dst.device, dtype=dst.dtype)
            if dst.shape == src.shape:
                dst.copy_(src)
            else:
                m = min(dst.shape[0], src.shape[0])
                dst[:m].copy_(src[:m])
        self.size = int(sd["size"])
        self.evicted_visits = int(sd["evicted_visits"])
        self.total_updates = int(sd["total_updates"])
        self.step_counter = int(sd.get("step_counter", 0))
        self._ep_actions = [int(a) for a in sd.get("ep_actions", [])]
        self._ep_rewards = [float(r) for r in sd.get("ep_rewards", [])]
        ek = sd.get("ep_keys")
        self._ep_keys = [ek[i].to(self.device).clone() for i in range(ek.shape[0])] if ek is not None else []
        self.tie_rng.set_state(sd["tie_rng"])
        self.eps_rng.set_state(sd["eps_rng"])
        if "warm_rng" in sd:
            self.warm_rng.set_state(sd["warm_rng"])
        self._eval = bool(sd.get("eval", False))
        self._pending = None
        self.tracker.reset_traces()
        return self

    def snapshot_for_eval(self) -> "MFEC":
        snap = MFEC(self.cfg, self.action_dim, self.device, self.seed)
        snap.load_state_dict(self.state_dict())
        snap.eval_mode(True)
        snap._ep_keys, snap._ep_actions, snap._ep_rewards = [], [], []
        snap._pending = None
        snap._warm_records = []
        snap.tracker.reset_traces()
        snap.tie_rng.manual_seed(12345)
        snap.eps_rng.manual_seed(12345)
        return snap
