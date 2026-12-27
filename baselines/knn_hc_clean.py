"""Clean k-NN hand-crafted-immediate-stats baseline (CleanKNN_HC).

Differences from the live-script inspiration:
- Removed RAM ``x_pos``/``y_pos``/``status`` reads and the ``+0.02*dx``
  position-delta reward bonus entirely; features come solely from the frozen
  sensory lens and tracker keys ``k_t``.
- No duplicate-row insertion: transitions merge into the nearest same-action
  note when cosine distance is below ``memory.merge_dist`` (online running-mean
  stats), or evict the LRU note when storage is full.
- No synthetic death-page multiplication: ``p_death`` is simply the empirical
  fraction of merged visits with ``terminated == True``.
- Online transition merging instead of hard folder directories.

Scoring is pure immediate-statistics k-NN (K=5, inverse-distance weights
``1/(d+0.05)``): ``score(a) = pred_r - 4.0 * pred_death``, with 0.0 for actions
having no stored notes (zero prior, no hand-crafted tie-break priors).
"""
from __future__ import annotations

import numpy as np
import torch

from gar.core.lens import FeatureTracker, SensoryLens

from .mfec import _gray_float, _gray_u8, _section


class CleanKNN_HC:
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
        self.eps_random = float(pcfg.get("eps_random", 0.05))
        self.warmup_steps = int(lcfg.get("warmup_steps", 2000))

        self.lens = SensoryLens(lcfg if lcfg else cfg.get("lens", {}), self.action_dim, device)
        self.tracker = FeatureTracker(self.lens)
        d_k = int(self.lens.d_k)

        self.keys = torch.zeros(self.max_notes, d_k, dtype=torch.float32, device=device)
        self.actions = torch.zeros(self.max_notes, dtype=torch.int64, device=device)
        self.r_bar = torch.zeros(self.max_notes, dtype=torch.float32, device=device)
        self.p_death = torch.zeros(self.max_notes, dtype=torch.float32, device=device)
        self.n = torch.zeros(self.max_notes, dtype=torch.int64, device=device)
        self.last_t = torch.zeros(self.max_notes, dtype=torch.int64, device=device)
        self.size = 0
        self.step_counter = 0
        self.evicted_visits = 0
        self.total_writes = 0

        self._eval = False
        self.tie_rng = torch.Generator(device="cpu").manual_seed(self.seed + 111)
        self.eps_rng = torch.Generator(device="cpu").manual_seed(self.seed + 222)
        self.warm_rng = torch.Generator(device="cpu").manual_seed(self.seed + 333)
        self._pending = None
        self._warm_records: list[tuple] = []

    def lens_sha256(self) -> str:
        return self.lens.lens_sha256()

    def eval_mode(self, flag: bool = True):
        self._eval = bool(flag)
        return self

    def _random_action(self, rng: torch.Generator) -> int:
        return int(torch.randint(self.action_dim, (1,), generator=rng).item())

    @torch.no_grad()
    def act(self, obs_rgb_uint8) -> int:
        if not bool(self.lens.lens_frozen):
            a = self._random_action(self.warm_rng)
            self._pending = (None, a, obs_rgb_uint8)
            return a
        enc = self.tracker.encode(_gray_u8(obs_rgb_uint8))
        self._last_enc = enc
        k = enc["k"].float().flatten().clone()
        scores = self._scores(k)
        eps = 0.0 if self._eval else self.eps_random
        if eps > 0.0 and float(torch.rand(1, generator=self.eps_rng).item()) < eps:
            a = self._random_action(self.eps_rng)
        else:
            mx = scores.max()
            candidates = torch.nonzero(scores == mx, as_tuple=False).squeeze(1)
            pick = int(torch.randint(candidates.numel(), (1,), generator=self.tie_rng).item())
            a = int(candidates[pick].item())
        self._pending = (k, a, None)
        return a

    @torch.no_grad()
    def observe(self, reward, next_obs_rgb_uint8, terminated, truncated) -> None:
        term, trunc = bool(terminated), bool(truncated)
        if not bool(self.lens.lens_frozen):
            if self._pending is not None:
                _, a, obs = self._pending
                self._warm_records.append((_gray_u8(obs), int(a), float(reward), _gray_u8(next_obs_rgb_uint8), term, trunc))
                self._pending = None
            if len(self._warm_records) >= self.warmup_steps:
                records = self._warm_records
                self._warm_records = []
                self.run_shared_warmup(records)
            return

        if self._pending is not None and self._pending[0] is not None:
            k, a, _ = self._pending
            self._write(k, a, float(reward), term)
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

        for gray_t, a, r, next_gray, term, trunc in gray_records:
            enc = self.tracker.encode(gray_t)
            k = enc["k"].float().flatten().clone()
            self._write(k, int(a), float(r), term)
            f_next = self.lens.f_tilde(next_gray)
            self.tracker.advance(f_next, enc["hf_t"], enc["hs_t"], term, trunc)
        self.tracker.reset_traces()
        self._warm_records = []
        self._pending = None

    def _write(self, k: torch.Tensor, a: int, r: float, terminated: bool) -> None:
        self.step_counter += 1
        self.total_writes += 1
        term_stat = 1.0 if terminated else 0.0
        idx = torch.nonzero(self.actions[: self.size] == int(a), as_tuple=False).squeeze(1) if self.size > 0 else None
        if idx is not None and idx.numel() > 0:
            d = 1.0 - self.keys[idx] @ k
            pos = int(torch.argmin(d).item())
            j = int(idx[pos].item())
            d_star = float(d[pos].item())
        else:
            j, d_star = -1, float("inf")

        if j >= 0 and d_star < self.merge_dist:
            n_old = float(self.n[j].item())
            self.r_bar[j] = (n_old * self.r_bar[j] + r) / (n_old + 1.0)
            self.p_death[j] = (n_old * self.p_death[j] + term_stat) / (n_old + 1.0)
            self.n[j] += 1
            self.last_t[j] = self.step_counter
        else:
            if self.size < self.max_notes:
                slot = self.size
                self.size += 1
            else:
                slot = int(torch.argmin(self.last_t[: self.size]).item())
                self.evicted_visits += int(self.n[slot].item())
            self.keys[slot].copy_(k)
            self.actions[slot] = int(a)
            self.r_bar[slot] = r
            self.p_death[slot] = term_stat
            self.n[slot] = 1
            self.last_t[slot] = self.step_counter

    def _scores(self, k: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(self.action_dim, dtype=torch.float32, device=self.device)
        if self.size == 0:
            return out
        for a in range(self.action_dim):
            idx = torch.nonzero(self.actions[: self.size] == a, as_tuple=False).squeeze(1)
            if idx.numel() == 0:
                continue
            d = 1.0 - self.keys[idx] @ k
            kk = min(5, int(idx.numel()))
            vals, pos = torch.topk(d, k=kk, largest=False)
            nn_idx = idx[pos]
            w = 1.0 / (vals + 0.05)
            w = w / w.sum()
            pred_r = (w * self.r_bar[nn_idx]).sum()
            pred_death = (w * self.p_death[nn_idx]).sum()
            out[a] = pred_r - 4.0 * pred_death
        return out

    def end_episode(self) -> None:
        self._pending = None
        self.tracker.reset_traces()

    @torch.no_grad()
    def state_dict(self) -> dict:
        return {
            "lens": self.lens.state_dict(),
            "keys": self.keys.detach().clone(),
            "actions": self.actions.detach().clone(),
            "r_bar": self.r_bar.detach().clone(),
            "p_death": self.p_death.detach().clone(),
            "n": self.n.detach().clone(),
            "last_t": self.last_t.detach().clone(),
            "size": int(self.size),
            "step_counter": int(self.step_counter),
            "evicted_visits": int(self.evicted_visits),
            "total_writes": int(self.total_writes),
            "tie_rng": self.tie_rng.get_state(),
            "eps_rng": self.eps_rng.get_state(),
            "warm_rng": self.warm_rng.get_state(),
            "eval": bool(self._eval),
        }

    @torch.no_grad()
    def load_state_dict(self, sd: dict):
        if "lens" in sd:
            self.lens.load_state_dict(sd["lens"])
        for name in ("keys", "actions", "r_bar", "p_death", "n", "last_t"):
            dst = getattr(self, name)
            src = sd[name].to(device=dst.device, dtype=dst.dtype)
            if dst.shape == src.shape:
                dst.copy_(src)
            else:
                dst[: min(dst.shape[0], src.shape[0])].copy_(src[: dst.shape[0]])
        self.size = int(sd["size"])
        self.step_counter = int(sd.get("step_counter", 0))
        self.evicted_visits = int(sd.get("evicted_visits", 0))
        self.total_writes = int(sd.get("total_writes", 0))
        self.tie_rng.set_state(sd["tie_rng"])
        self.eps_rng.set_state(sd["eps_rng"])
        if "warm_rng" in sd:
            self.warm_rng.set_state(sd["warm_rng"])
        self._eval = bool(sd.get("eval", False))
        self._pending = None
        self.tracker.reset_traces()
        return self

    def snapshot_for_eval(self) -> "CleanKNN_HC":
        snap = CleanKNN_HC(self.cfg, self.action_dim, self.device, self.seed)
        snap.load_state_dict(self.state_dict())
        snap.eval_mode(True)
        snap._pending = None
        snap._warm_records = []
        snap.tracker.reset_traces()
        snap.tie_rng.manual_seed(12345)
        snap.eps_rng.manual_seed(12345)
        return snap
