"""ExternalKeyMFEC: stock MFEC memory learner fed unit-norm keys from an external perception encoder.

Subclasses baselines.mfec.MFEC without modifying it. Keeps exact MFEC Monte Carlo
return updates, merge-or-LRU-insert rules, Gaussian kernel weighting, exploration
and tie-breaking logic. Only where keys come from changes.

Supported key sources (all produce unit-norm float32 lookup keys):
  - "B_k": stock GAR SensoryLens lookup key k_t (identical FeatureTracker math to stock MFEC)
  - "A_16": 256-d raw 16x16 average-pooled grayscale (no fitted parameters), L2-normalized
  - "C_8x8": 1024-d SpatialSensoryEncoder (frozen filter bank F fit on the 2,000 shared
             warm-up transitions only; mu_c/sigma_c normalization fit on those same
             2,000 lived warm-up observations only — never offline dataset episodes), L2-normalized
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch

from baselines.mfec import MFEC, _gray_u8
from gar.core.adapters import gray_to_uint8, rgb_to_gray
from gar.core.config import load_config
from gar.core.lens import SensoryLens
from perception.representations import RawPixelsEncoder, SpatialSensoryEncoder

VALID_ENCODERS = ("B_k", "A_16", "C_8x8")


class ExternalKeyMFEC(MFEC):
    def __init__(
        self,
        encoder_kind: str = "B_k",
        cfg: dict | None = None,
        action_dim: int = 4,
        device: str = "cuda",
        seed: int = 0,
        merge_dist: float | None = None,
        sigma_k: float | None = None,
        key_dim: int | None = None,
    ):
        if encoder_kind not in VALID_ENCODERS:
            raise ValueError(f"Unknown encoder_kind {encoder_kind!r}; expected {VALID_ENCODERS}")
        cfg = load_config("configs/gar1_default.yaml") if cfg is None else cfg
        super().__init__(cfg, action_dim=action_dim, device=device, seed=seed)
        if merge_dist is not None:
            self.merge_dist = float(merge_dist)
        if sigma_k is not None:
            self.sigma_k = float(sigma_k)
        self.encoder_kind = encoder_kind

        if key_dim is None:
            key_dim = {"B_k": 512, "A_16": 256, "C_8x8": 1024}[encoder_kind]
        self.key_dim = int(key_dim)
        # Preallocate fixed-shape table for external key width (same preallocated tensor rule)
        self.keys = torch.zeros(self.max_notes, self.key_dim, dtype=torch.float32, device=device)

        # Extra encoders used for non-stock keys
        self._raw_enc: RawPixelsEncoder | None = None
        self._spat_enc: SpatialSensoryEncoder | None = None
        if encoder_kind == "A_16":
            self._raw_enc = RawPixelsEncoder("A_16", device=device)
        elif encoder_kind == "C_8x8":
            self._spat_enc = SpatialSensoryEncoder("C_8x8", device=device)
        self._pending_rgb_next: np.ndarray | None = None

    # ------------------------------------------------------------------
    # Encoder helpers (pure of key table; trace state only in tracker/encoder)
    # ------------------------------------------------------------------

    def _lens_module(self) -> SensoryLens:
        if self._spat_enc is not None:
            return self._spat_enc.lens
        return self.lens

    def lens_sha256(self) -> str:
        return self._lens_module().lens_sha256()

    @torch.no_grad()
    def _key_from_obs(self, rgb_or_gray: np.ndarray) -> torch.Tensor:
        if self.encoder_kind == "B_k":
            enc = self.tracker.encode(_gray_u8(rgb_or_gray))
            k = enc["k"].float().flatten().clone()
            self._last_bk_enc = enc
            return k
        if self.encoder_kind == "A_16":
            assert self._raw_enc is not None
            rgb = np.array(rgb_or_gray, dtype=np.uint8, copy=True)
            if rgb.ndim == 2:
                rgb = np.repeat(rgb[:, :, None], 3, axis=2)
            t = torch.from_numpy(np.ascontiguousarray(rgb[None, ...])).to(self.device)
            v = self._raw_enc.encode_tensor(t)[0].float()
            return v / (torch.linalg.vector_norm(v) + 1e-12)
        # C_8x8: use SpatialSensoryEncoder on uint8 RGB frame
        assert self._spat_enc is not None
        arr = np.array(rgb_or_gray, dtype=np.uint8, copy=True)
        if arr.ndim == 2:
            arr = np.repeat(arr[:, :, None], 3, axis=2)
        t = torch.from_numpy(np.ascontiguousarray(arr)).to(self.device)
        v = self._spat_enc.encode_tensor(t.unsqueeze(0))[0].float()
        return v / (torch.linalg.vector_norm(v) + 1e-12)

    @torch.no_grad()
    def _advance_stream(self, next_obs: np.ndarray, term: bool, trunc: bool) -> None:
        if self.encoder_kind == "B_k":
            enc = getattr(self, "_last_bk_enc", None)
            f_next = self.lens.f_tilde(_gray_u8(next_obs))
            if enc is not None:
                self.tracker.advance(f_next, enc["hf_t"], enc["hs_t"], term, trunc)
            else:
                self.tracker.reset_traces()

    # ------------------------------------------------------------------
    # Overrides: warm-up, act/observe, MC episode flush guard, fast exact q
    # ------------------------------------------------------------------

    def run_shared_warmup(self, records) -> None:
        if bool(self.lens.lens_frozen):
            return
        gray_records = [(_gray_u8(r[0]), int(r[1]), float(r[2]), _gray_u8(r[3]), bool(r[4]), bool(r[5])) for r in records]
        # 1. Fit frozen filter bank on warm-up grays (for B_k this is self.lens; for C_8x8 freeze its lens too)
        self.lens.freeze_from_grays(gray_records)
        if self._spat_enc is not None:
            if not self._spat_enc.lens_frozen:
                self._spat_enc.lens.freeze_from_grays(gray_records)
            # Fit C normalization on the lived warm-up observations ONLY
            warm_rgb = [np.asarray(r[0], dtype=np.uint8) for r in records]
            if warm_rgb[0].ndim == 2:
                warm_rgb = [np.repeat(x[:, :, None], 3, axis=2) for x in warm_rgb]
            self._spat_enc.fit_normalization_on_episodes([np.stack(warm_rgb, axis=0)])

        # 2. Convert warm-up stream causally into keys and replay exact MFEC MC flushes
        seg_keys: list[torch.Tensor] = []
        seg_actions: list[int] = []
        seg_rewards: list[float] = []
        for i, (gray_t, a, r, next_gray, term, trunc) in enumerate(gray_records):
            if self.encoder_kind == "B_k":
                enc = self.tracker.encode(gray_t)
                k = enc["k"].float().flatten().clone()
                f_next = self.lens.f_tilde(next_gray)
                self.tracker.advance(f_next, enc["hf_t"], enc["hs_t"], term, trunc)
            else:
                orig_t = records[i][0]
                k = self._key_from_obs(orig_t)
            seg_keys.append(k)
            seg_actions.append(int(a))
            seg_rewards.append(float(r))
            if term or trunc:
                self._flush_mc_segment(seg_keys, seg_actions, seg_rewards)
                seg_keys, seg_actions, seg_rewards = [], [], []
        if seg_keys:
            self._flush_mc_segment(seg_keys, seg_actions, seg_rewards)
        self.tracker.reset_traces()
        self._last_ep_enc = None
        self._ep_keys, self._ep_actions, self._ep_rewards = [], [], []

    def act(self, obs_rgb_uint8) -> int:
        if not bool(self._lens_module().lens_frozen):
            a = self._random_action(self.warm_rng)
            self._pending = (obs_rgb_uint8, a)
            return a
        k = self._key_from_obs(obs_rgb_uint8)
        a = self._select_action(k)
        self._pending = (k, a)
        return int(a)

    def observe(self, reward, next_obs_rgb_uint8, terminated, truncated) -> None:
        term, trunc = bool(terminated), bool(truncated)
        if not bool(self._lens_module().lens_frozen):
            # Live warm-up path (not used by runner which calls run_shared_warmup, kept consistent with stock)
            if self._pending is not None:
                obs, a = self._pending
                self._warm_records.append((_gray_u8(obs), int(a), float(reward), _gray_u8(next_obs_rgb_uint8), term, trunc))
                self._pending = None
            if len(self._warm_records) >= self.warmup_steps:
                records = self._warm_records
                self._warm_records = []
                self.run_shared_warmup(records)
            return

        # Strict evaluation purity: NEVER append episode buffers or write memory in eval_mode
        if not self._eval and self._pending is not None:
            k, a = self._pending
            self._ep_keys.append(k)
            self._ep_actions.append(int(a))
            self._ep_rewards.append(float(reward))
        self._pending = None
        self._advance_stream(next_obs_rgb_uint8, term, trunc)

    def end_episode(self) -> None:
        if not self._eval and self._ep_keys:
            keys, actions, rewards = self._ep_keys, self._ep_actions, self._ep_rewards
            self._ep_keys, self._ep_actions, self._ep_rewards = [], [], []
            self._flush_mc_segment(keys, actions, rewards)
        self._ep_keys, self._ep_actions, self._ep_rewards = [], [], []
        self._pending = None
        self.tracker.reset_traces()

    @torch.no_grad()
    def _q_values(self, k: torch.Tensor) -> torch.Tensor:
        """Vectorized exact-math equivalent of stock MFEC._q_values (1 GPU->CPU sync-free until caller).

        Non-matching action distances are masked to +inf so topk over all notes returns
        the exact top min(K, count_a) neighbors per action; padded inf slots get weight 0.
        """
        q = torch.zeros(self.action_dim, dtype=torch.float32, device=self.device)
        if self.size == 0:
            return q
        d_all = 1.0 - (self.keys[: self.size] @ k)  # [size]
        acts = self.actions[: self.size]
        a_idx = torch.arange(self.action_dim, device=self.device).unsqueeze(0)  # [1, A]
        mask = acts.unsqueeze(1) == a_idx  # [size, A]
        inf_val = torch.tensor(float("inf"), dtype=torch.float32, device=self.device)
        d_masked = torch.where(mask, d_all.unsqueeze(1), inf_val)
        kk = min(self.k_neighbors, self.size)
        vals, pos = torch.topk(d_masked, k=kk, dim=0, largest=False)  # [kk, A]
        valid = torch.isfinite(vals)
        w = torch.where(valid, torch.exp(-(vals * vals) / (2.0 * self.sigma_k * self.sigma_k)), torch.zeros_like(vals))
        num = (w * self.Q[pos]).sum(dim=0)
        denom = w.sum(dim=0)
        q = torch.where(denom > 0.0, num / denom.clamp_min(1e-30), q)
        return q

    @torch.no_grad()
    def state_dict(self) -> dict:
        sd = super().state_dict()
        sd["encoder_kind"] = self.encoder_kind
        sd["key_dim"] = self.key_dim
        sd["merge_dist"] = float(self.merge_dist)
        sd["sigma_k"] = float(self.sigma_k)
        if self._spat_enc is not None:
            # lens already in sd["lens"] — keep SpatialSensoryEncoder mu_c/sigma_c
            sd["spat_mu_c"] = self._spat_enc.mu_c.detach().cpu().clone() if self._spat_enc.mu_c is not None else None
            sd["spat_sigma_c"] = self._spat_enc.sigma_c.detach().cpu().clone() if self._spat_enc.sigma_c is not None else None
        return sd

    @torch.no_grad()
    def load_state_dict(self, sd: dict):
        super().load_state_dict(sd)
        self.key_dim = int(sd.get("key_dim", self.key_dim))
        if self._spat_enc is not None and sd.get("spat_mu_c") is not None:
            self._spat_enc.lens.load_state_dict(sd["lens"])
            self._spat_enc.mu_c = sd["spat_mu_c"].to(device=self.device, dtype=torch.float32).clone()
            self._spat_enc.sigma_c = sd["spat_sigma_c"].to(device=self.device, dtype=torch.float32).clone()
            self._spat_enc.normalization_fit_split = "warmup"
        return self

    @torch.no_grad()
    def snapshot_for_eval(self) -> "ExternalKeyMFEC":
        snap = ExternalKeyMFEC(
            encoder_kind=self.encoder_kind,
            cfg=self.cfg,
            action_dim=self.action_dim,
            device=str(self.device),
            seed=self.seed,
            merge_dist=self.merge_dist,
            sigma_k=self.sigma_k,
            key_dim=self.key_dim,
        )
        snap.load_state_dict(self.state_dict())
        snap.eval_mode(True)
        snap._ep_keys, snap._ep_actions, snap._ep_rewards = [], [], []
        snap._pending = None
        snap._warm_records = []
        snap.tracker.reset_traces()
        snap.tie_rng.manual_seed(12345)
        snap.eps_rng.manual_seed(12345)
        return snap


@torch.no_grad()
def vectorized_q_values(agent: MFEC, k: torch.Tensor) -> torch.Tensor:
    """Exact-math vectorized MFEC._q_values shared by ExternalKeyMFEC and StockMFECFastQ."""
    q = torch.zeros(agent.action_dim, dtype=torch.float32, device=agent.device)
    if agent.size == 0:
        return q
    d_all = 1.0 - (agent.keys[: agent.size] @ k)
    acts = agent.actions[: agent.size]
    a_idx = torch.arange(agent.action_dim, device=agent.device).unsqueeze(0)
    mask = acts.unsqueeze(1) == a_idx
    inf_val = torch.tensor(float("inf"), dtype=torch.float32, device=agent.device)
    d_masked = torch.where(mask, d_all.unsqueeze(1), inf_val)
    kk = min(agent.k_neighbors, agent.size)
    vals, pos = torch.topk(d_masked, k=kk, dim=0, largest=False)
    valid = torch.isfinite(vals)
    w = torch.where(valid, torch.exp(-(vals * vals) / (2.0 * agent.sigma_k * agent.sigma_k)), torch.zeros_like(vals))
    num = (w * agent.Q[pos]).sum(dim=0)
    denom = w.sum(dim=0)
    q = torch.where(denom > 0.0, num / denom.clamp_min(1e-30), q)
    return q


class StockMFECFastQ(MFEC):
    """Stock MFEC with default (untuned) hyperparameters; ONLY _q_values vectorized with identical math.

    Used for the untuned sanity row so it runs at comparable throughput without the
    many tiny per-action CUDA/CPU kernel launches of stock _q_values.
    """

    @torch.no_grad()
    def _q_values(self, k: torch.Tensor) -> torch.Tensor:
        return vectorized_q_values(self, k)
